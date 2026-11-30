"""Compile the isolated CUDA forward with bundled NVRTC and retain the frozen VJP."""

import ctypes as ct
from ctypes.util import find_library
import hashlib
import importlib.util
from pathlib import Path

import torch

from diff_uk_qp_gpu import DiffUKQP, H, ImplicitJerk, Solution, XY_MAX, Z_MAX

HERE = Path(__file__).resolve().parent


def bind(lib, name, *argtypes):
    func = getattr(lib, name)
    func.argtypes = argtypes
    func.restype = ct.c_int
    return func


def checked(code, operation):
    if code != 0:
        raise RuntimeError(f"{operation} failed with native status {code}")


class Kernel:
    def __init__(self, source):
        spec = importlib.util.find_spec("nvidia.cuda_nvrtc")
        runtime = Path(next(iter(spec.submodule_search_locations))) / "lib/libnvrtc.so.12"
        nvrtc = ct.CDLL(str(runtime))
        pointer = ct.c_void_p
        program = pointer()
        size_t_p = ct.POINTER(ct.c_size_t)
        create = bind(nvrtc, "nvrtcCreateProgram", ct.POINTER(pointer), ct.c_char_p, ct.c_char_p,
                      ct.c_int, pointer, pointer)
        compile_program = bind(nvrtc, "nvrtcCompileProgram", pointer, ct.c_int, ct.POINTER(ct.c_char_p))
        log_size = bind(nvrtc, "nvrtcGetProgramLogSize", pointer, size_t_p)
        get_log = bind(nvrtc, "nvrtcGetProgramLog", pointer, pointer)
        ptx_size = bind(nvrtc, "nvrtcGetPTXSize", pointer, size_t_p)
        get_ptx = bind(nvrtc, "nvrtcGetPTX", pointer, pointer)
        destroy = bind(nvrtc, "nvrtcDestroyProgram", ct.POINTER(pointer))
        checked(create(ct.byref(program), source.read_bytes(), source.name.encode(), 0, None, None), "nvrtcCreateProgram")
        major, minor = torch.cuda.get_device_capability()
        options = (ct.c_char_p * 2)(f"--gpu-architecture=compute_{major}{minor}".encode(), b"--std=c++17")
        try:
            status = compile_program(program, len(options), options)
            if status:
                size = ct.c_size_t()
                checked(log_size(program, ct.byref(size)), "nvrtcGetProgramLogSize")
                message = ct.create_string_buffer(size.value)
                checked(get_log(program, message), "nvrtcGetProgramLog")
                raise RuntimeError(message.value.decode(errors="replace"))
            size = ct.c_size_t()
            checked(ptx_size(program, ct.byref(size)), "nvrtcGetPTXSize")
            ptx = ct.create_string_buffer(size.value)
            checked(get_ptx(program, ptx), "nvrtcGetPTX")
        finally:
            checked(destroy(ct.byref(program)), "nvrtcDestroyProgram")
        lib = ct.CDLL(find_library("cuda") or "/usr/lib/wsl/lib/libcuda.so.1")
        module = pointer()
        self.kernel = pointer()
        checked(bind(lib, "cuModuleLoadData", ct.POINTER(pointer), pointer)(ct.byref(module), ptx), "cuModuleLoadData")
        checked(bind(lib, "cuModuleGetFunction", ct.POINTER(pointer), pointer, ct.c_char_p)(
            ct.byref(self.kernel), module, b"ukqp_admm"), "cuModuleGetFunction")
        self.module = module
        self.launch = bind(lib, "cuLaunchKernel", pointer, *([ct.c_uint] * 7), pointer, pointer, pointer)

    def __call__(self, args, count, block, stream):
        pointers = (ct.c_void_p * len(args))(*(ct.addressof(value) for value in args))
        checked(self.launch(self.kernel, count, 1, 1, block, 1, 1, 0, stream, pointers, None), "cuLaunchKernel")


class FusedUKQP(DiffUKQP):
    def __init__(self, iterations=650):
        super().__init__(mode="implicit_fp")
        self.iterations = iterations
        torch.cuda.init()
        # Establish PyTorch's primary CUDA context on this host thread before driver calls.
        context_token = torch.empty((), device="cuda")
        self._kernel = Kernel(HERE / "fused_uk_qp_cuda.cu")

    def describe(self):
        path = HERE / "fused_uk_qp_cuda.cu"
        return dict(method="NVRTC CUDA, fused frozen two-block ADMM", iterations=self.iterations,
                    block_threads=64, cholesky_factors_per_frame=1, core_kernel_launches=1,
                    cuda_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    note="NVRTC from installed CUDA wheel; no system compiler or historical changes.")

    def solve_fused(self, p):
        count = p.linear.shape[0]
        state = torch.empty((count, 265), device=p.linear.device, dtype=p.linear.dtype)
        ordered = (p.L.contiguous(), p.normals.contiguous(), p.mask.contiguous(), p.bound.contiguous(),
                   p.a_free.contiguous(), p.v_free.contiguous(), p.r_free.contiguous(), p.linear.contiguous(),
                   self.Hinv, self.ga, self.gv)
        args = [ct.c_void_p(tensor.data_ptr()) for tensor in ordered]
        args.extend((ct.c_int(self.iterations), ct.c_void_p(state.data_ptr())))
        self._kernel(args, count, 64, torch.cuda.current_stream(p.linear.device).cuda_stream)
        j, zj, za, zw, uj, ua, uw, rest = state.split((12, 12, 12, 12, 12, 12, 12, 181), dim=-1)
        ur, xi, zeta = rest.split((144, 36, 1), dim=-1)
        def reshape(value):
            return value.reshape(count, H, 3)
        return (reshape(j), (reshape(zj), reshape(za), reshape(zw), ur.reshape(count, 36, H)),
                (reshape(uj), reshape(ua), reshape(uw), ur.reshape(count, 36, H)), (xi, zeta.squeeze(-1)))

    def forward(self, target, v0, a0, N, b, mask):
        if target.dtype != torch.float32 or not target.is_cuda:
            raise ValueError("The fused benchmark implementation requires CUDA FP32 inputs")
        with torch.no_grad():
            p = self.prepare(target, v0, a0, N, b, mask)
            j, z, dual, slack = self.solve_fused(p)
            derivative = self.implicit_derivative(p, z, dual, slack) if target.requires_grad else None
        if derivative is not None:
            j = ImplicitJerk.apply(target, j, derivative)
        j = self.recover_feasible_jerk(j, p.a_free[:, 0])
        _, a, v, r = self.primal_fields(j, p)
        xi = torch.where(p.mask.squeeze(-1), (r - p.bound).amax(dim=-1).clamp_min(0.), 0.)
        zeta = torch.maximum((v[..., :2].norm(dim=-1) - XY_MAX).amax(dim=-1),
                             (v[..., 2].abs() - Z_MAX).amax(dim=-1)).clamp_min(0.)
        return Solution(j.flatten(1), a, v, xi, zeta, v[:, 0],
                        (v * self.gamma[:, None]).sum(dim=1) / self.gamma.sum(), v[:, -1])

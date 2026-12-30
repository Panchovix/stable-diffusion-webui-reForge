# Adapted from Haoming02/sd-webui-forge-classic, neo, 76586f6a (AGPL-3.0).
# Original forecaster: https://github.com/ruwwww/comfyui-spectrum-sdxl

import logging
import math
from collections import OrderedDict

import torch

_TRITON_STATE: dict[str, object] = {"checked": False, "kernel": None}


def _get_triton_weighted_sum_kernel():
    if _TRITON_STATE["checked"]:
        return _TRITON_STATE["kernel"]
    _TRITON_STATE["checked"] = True
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _weighted_sum_k_kernel(
            p0, p1, p2, p3, p4, p5, p6, p7,
            out_ptr,
            w0, w1, w2, w3, w4, w5, w6, w7,
            n_elements,
            K: tl.constexpr,
            BLOCK_SIZE: tl.constexpr,
        ):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements

            acc = tl.load(p0 + offs, mask=mask, other=0.0).to(tl.float32) * w0
            if K >= 2:
                acc += tl.load(p1 + offs, mask=mask, other=0.0).to(tl.float32) * w1
            if K >= 3:
                acc += tl.load(p2 + offs, mask=mask, other=0.0).to(tl.float32) * w2
            if K >= 4:
                acc += tl.load(p3 + offs, mask=mask, other=0.0).to(tl.float32) * w3
            if K >= 5:
                acc += tl.load(p4 + offs, mask=mask, other=0.0).to(tl.float32) * w4
            if K >= 6:
                acc += tl.load(p5 + offs, mask=mask, other=0.0).to(tl.float32) * w5
            if K >= 7:
                acc += tl.load(p6 + offs, mask=mask, other=0.0).to(tl.float32) * w6
            if K >= 8:
                acc += tl.load(p7 + offs, mask=mask, other=0.0).to(tl.float32) * w7

            tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)

        _TRITON_STATE["kernel"] = (triton, _weighted_sum_k_kernel)
    except Exception:
        _TRITON_STATE["kernel"] = None
    return _TRITON_STATE["kernel"]


def _weighted_sum_tensors(
    tensors: list[torch.Tensor],
    weights: list[float],
    out_dtype: torch.dtype,
    out_shape,
) -> torch.Tensor:
    k = len(tensors)
    t0 = tensors[0]
    n_el = t0.numel()

    if 1 <= k <= 8 and t0.is_cuda and n_el >= 4096:
        triton_pair = _get_triton_weighted_sum_kernel()
        if triton_pair is not None:
            triton_mod, kernel = triton_pair
            try:
                out = torch.empty(n_el, device=t0.device, dtype=out_dtype)
                ptrs = [t if t.is_contiguous() else t.contiguous() for t in tensors]
                while len(ptrs) < 8:
                    ptrs.append(ptrs[0])
                ws = [float(val) for val in weights] + [0.0] * (8 - k)
                grid = (triton_mod.cdiv(n_el, 1024),)
                with torch.cuda.device(t0.device):
                    kernel[grid](
                        ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5], ptrs[6], ptrs[7],
                        out,
                        ws[0], ws[1], ws[2], ws[3], ws[4], ws[5], ws[6], ws[7],
                        n_el, K=k, BLOCK_SIZE=1024, num_warps=4,
                    )
                return out.view(out_shape)
            except Exception as exc:
                logging.warning("Spectrum: fused Triton weighted sum failed (%s), falling back to PyTorch", exc)
                _TRITON_STATE["kernel"] = None

    acc = tensors[0].to(torch.float32, copy=True).mul_(float(weights[0]))
    for t, wi in zip(tensors[1:], weights[1:]):
        if wi != 0.0:
            acc.add_(t.to(torch.float32), alpha=float(wi))
    return acc.to(out_dtype).view(out_shape)


class FastChebyshevForecaster:
    def __init__(self, m: int, lam: float, steps: int):
        self.M = m
        self.K = max(m + 2, 8)
        self.lam = lam
        self.H_buf = []
        self.T_buf = []
        self.time_buf = []
        self.shape = None
        self.dtype = None
        self.t_max = float(steps)

    def _taus(self, t: float) -> float:
        return (t / self.t_max) * 2.0 - 1.0

    def _build_design(self, taus: torch.Tensor) -> torch.Tensor:
        taus = taus.reshape(-1, 1)
        T = [torch.ones((taus.shape[0], 1), device=taus.device, dtype=taus.dtype)]
        if self.M > 0:
            T.append(taus)
            for _ in range(2, self.M + 1):
                T.append(2 * taus * T[-1] - T[-2])
        return torch.cat(T[: self.M + 1], dim=1)

    def _solve_scalar_weights(self, cnt: int, w: float) -> list[float]:
        K = len(self.H_buf)
        T = torch.tensor(self.T_buf, dtype=torch.float64)
        X = self._build_design(T)
        eye = torch.eye(self.M + 1, dtype=torch.float64)
        XtX = X.T @ X + float(self.lam) * eye

        tau_star = torch.tensor([self._taus(cnt)], dtype=torch.float64)
        x_star = self._build_design(tau_star).reshape(-1, 1)

        try:
            L = torch.linalg.cholesky(XtX)
            sol = torch.cholesky_solve(x_star, L)
        except RuntimeError:
            jitter = float(1e-5 * XtX.diag().mean())
            if not math.isfinite(jitter) or jitter <= 0.0:
                jitter = 1e-12
            try:
                L = torch.linalg.cholesky(XtX + jitter * eye)
                sol = torch.cholesky_solve(x_star, L)
            except RuntimeError:
                sol = torch.linalg.lstsq(XtX + jitter * eye, x_star).solution

        w_cheb = (X @ sol).squeeze(1).tolist()
        blend = float(w)
        weights = [blend * c for c in w_cheb]
        one_m = 1.0 - blend
        if K >= 2:
            dt_last = float(self.time_buf[-1] - self.time_buf[-2])
            k_slope = float(cnt - self.time_buf[-1]) / dt_last if dt_last > 1e-8 else 1.0
            weights[-1] += one_m * (1.0 + k_slope)
            weights[-2] += one_m * (-k_slope)
        else:
            weights[-1] += one_m
        return weights

    def update(self, cnt: int, h: torch.Tensor):
        if self.shape and h.shape != self.shape:
            self.reset_buffers()

        self.shape = h.shape
        self.dtype = h.dtype

        self.H_buf.append(h.detach().reshape(-1))
        self.T_buf.append(self._taus(cnt))
        self.time_buf.append(cnt)
        if len(self.H_buf) > self.K:
            self.H_buf.pop(0)
            self.T_buf.pop(0)
            self.time_buf.pop(0)

    def predict(self, cnt: int, w: float) -> torch.Tensor:
        weights = self._solve_scalar_weights(cnt, w)
        return _weighted_sum_tensors(self.H_buf, weights, self.dtype, self.shape)

    def reset_buffers(self):
        self.H_buf.clear()
        self.T_buf.clear()
        self.time_buf.clear()


def _patches_replace_key(opts):
    patches_replace = opts.get("patches_replace")
    if not isinstance(patches_replace, dict) or not patches_replace:
        return ()
    items = []
    for name in sorted(patches_replace, key=str):
        blocks = patches_replace[name]
        if isinstance(blocks, dict):
            if blocks:
                items.append((name, tuple(sorted(blocks.keys(), key=repr))))
        elif blocks:
            items.append((name, repr(blocks)))
    return tuple(items)


class SpectrumNode:
    @staticmethod
    def patch(model, steps, w, m, lam, window_size, flex_window, warmup_steps, stop_caching_step, *, hires=None, counts=None):
        """One wrapper per sampling job. Native Hires can reuse the same patcher."""
        patched = model.clone()
        previous = patched.model_options.get("model_function_wrapper")
        histories = OrderedDict()
        counts = counts if counts is not None else {"full": 0, "predicted": 0}
        max_histories = [8]
        grid_cache = [None, None]

        def _grid_step_index(grid, t):
            if not isinstance(grid, torch.Tensor) or grid.ndim != 1 or grid.numel() < 2:
                return None
            if grid is grid_cache[0]:
                vals = grid_cache[1]
            else:
                vals = grid.detach().to("cpu", dtype=torch.float64).tolist()
                grid_cache[0] = grid
                grid_cache[1] = vals
            n_steps = len(vals) - 1
            if vals[0] <= vals[-1]:
                return None
            for i in range(n_steps):
                hi, lo = vals[i], vals[i + 1]
                if t >= lo:
                    span = hi - lo
                    frac = max(hi - t, 0.0) / span if span > 1e-12 else 0.0
                    return min(max(int(i + frac + 1e-4), 0), n_steps - 1)
            return n_steps - 1

        def _make_key(model_function, hr_steps, args, opts, x, n):
            return (
                id(getattr(model_function, "__self__", model_function)),
                hr_steps is not None,
                tuple(args.get("cond_or_uncond") or ()),
                tuple(opts.get("uuids") or ()),
                _patches_replace_key(opts),
                x.shape,
                x.device,
                x.dtype,
                n,
            )

        def _trim_histories():
            cap = max(8, max_histories[0])
            while len(histories) > cap:
                histories.popitem(last=False)

        def pp_set_active_microbatches(num_microbatches: int):
            max_histories[0] = max(8, int(num_microbatches) * 2)

        def pp_check_microbatch(model_function, args, *, active_microbatches=None):
            """Main-thread PP gate check for Spectrum.

            Returns `(hit, predicted_output, commit_state)`:
            - If `hit` is True, `predicted_output` is computed immediately via `_weighted_sum_tensors` on `d_0`.
            - If `hit` is False, dispatch full compute in the 1F1B wave and then call `pp_commit_microbatch(output, commit_state)` on the main thread.
            """
            if active_microbatches is not None:
                pp_set_active_microbatches(active_microbatches)
            x, sigma, cond = args["input"], args["timestep"], args["c"]
            if not isinstance(x, torch.Tensor) or x.is_nested or not x.is_floating_point():
                return False, None, {"bypass": True}
            opts = cond.get("transformer_options") or {}
            grid = opts.get("sample_sigmas")
            hr_steps = hires() if hires else None
            n = len(grid) - 1 if isinstance(grid, torch.Tensor) and grid.ndim == 1 else hr_steps or steps
            stop = int(n * stop_caching_step)
            if stop <= max(1, warmup_steps) or (window_size == 1 and not flex_window):
                return False, None, {"bypass": True}

            key = _make_key(model_function, hr_steps, args, opts, x, n)
            t = float(sigma.reshape(-1)[0]) if isinstance(sigma, torch.Tensor) else float(sigma)
            grid_step = _grid_step_index(grid, t)
            state = histories.pop(key, None)
            if state is None or t >= state[0]:
                count, cached, window = 0, 0, float(window_size)
                fit = FastChebyshevForecaster(m=m, lam=lam, steps=n)
            else:
                _, count, cached, window, fit = state
            step_for_stop = max(count, grid_step) if grid_step is not None else count
            if step_for_stop >= stop:
                return False, None, {
                    "bypass": False,
                    "key": key,
                    "t": t,
                    "count": count,
                    "cached": cached,
                    "window": window,
                    "fit": None,
                    "x_shape": x.shape,
                    "update_fit": False,
                }
            if count < warmup_steps or not fit.H_buf or cached + 1 >= math.floor(window):
                return False, None, {
                    "bypass": False,
                    "key": key,
                    "t": t,
                    "count": count,
                    "cached": cached,
                    "window": window,
                    "fit": fit,
                    "x_shape": x.shape,
                    "update_fit": True,
                }
            output = fit.predict(count, w).to(x.dtype)
            counts["predicted"] += 1
            cached += 1
            histories[key] = t, count + 1, cached, window, fit
            _trim_histories()
            return True, output, None

        def pp_commit_microbatch(output, state):
            """Main-thread post-wave Spectrum state update for a computed microbatch."""
            counts["full"] += 1
            if state is None or state.get("bypass"):
                return output
            key = state["key"]
            t = state["t"]
            count = state["count"]
            cached = state["cached"]
            window = state["window"]
            fit = state["fit"]
            if state["update_fit"]:
                if not isinstance(output, torch.Tensor) or output.is_nested or output.shape != state["x_shape"]:
                    return output
                fit.update(count, output)
                if count >= warmup_steps:
                    window += flex_window
                cached = 0
            histories[key] = t, count + 1, cached, window, fit
            _trim_histories()
            return output

        def run(model_function, args):
            x, sigma, cond = args["input"], args["timestep"], args["c"]

            def full():
                counts["full"] += 1
                if previous is not None:
                    return previous(model_function, args)
                return model_function(x, sigma, **cond)

            if not isinstance(x, torch.Tensor) or x.is_nested or not x.is_floating_point():
                return full()
            opts = cond.get("transformer_options") or {}
            grid = opts.get("sample_sigmas")
            hr_steps = hires() if hires else None
            n = len(grid) - 1 if isinstance(grid, torch.Tensor) and grid.ndim == 1 else hr_steps or steps
            stop = int(n * stop_caching_step)
            if stop <= max(1, warmup_steps) or (window_size == 1 and not flex_window):
                return full()

            # Batch splitting, composable prompts, SLG/PAG block overrides, refiners
            # and experts must never predict from another branch's output, even at
            # the same size.
            key = _make_key(model_function, hr_steps, args, opts, x, n)
            t = float(sigma.reshape(-1)[0]) if isinstance(sigma, torch.Tensor) else float(sigma)
            grid_step = _grid_step_index(grid, t)
            state = histories.pop(key, None)
            if state is None or t >= state[0]:
                count, cached, window = 0, 0, float(window_size)
                fit = FastChebyshevForecaster(m=m, lam=lam, steps=n)
            else:
                _, count, cached, window, fit = state
            step_for_stop = max(count, grid_step) if grid_step is not None else count
            if step_for_stop >= stop:
                # Keep just the position until the next pass, release cached tensors.
                fit = None
                output = full()
            elif count < warmup_steps or not fit.H_buf or cached + 1 >= math.floor(window):
                output = full()
                if not isinstance(output, torch.Tensor) or output.is_nested or output.shape != x.shape:
                    return output
                fit.update(count, output)
                if count >= warmup_steps:
                    window += flex_window
                cached = 0
            else:
                output = fit.predict(count, w).to(x.dtype)
                counts["predicted"] += 1
                cached += 1
            histories[key] = t, count + 1, cached, window, fit
            _trim_histories()
            return output

        run.is_spectrum_wrapper = True
        run.pp_previous_wrapper = previous
        run.pp_set_active_microbatches = pp_set_active_microbatches
        run.pp_check_microbatch = pp_check_microbatch
        run.pp_commit_microbatch = pp_commit_microbatch
        patched.set_model_unet_function_wrapper(run)
        return patched

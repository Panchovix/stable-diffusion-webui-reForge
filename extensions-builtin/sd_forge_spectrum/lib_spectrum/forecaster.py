# Adapted from Haoming02/sd-webui-forge-classic, neo, 76586f6a (AGPL-3.0).
# Original forecaster: https://github.com/ruwwww/comfyui-spectrum-sdxl

import math
from collections import OrderedDict

import torch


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
        T = [torch.ones((taus.shape[0], 1), device=taus.device, dtype=torch.float32)]
        if self.M > 0:
            T.append(taus)
            for _ in range(2, self.M + 1):
                T.append(2 * taus * T[-1] - T[-2])
        return torch.cat(T[: self.M + 1], dim=1)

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
        device = self.H_buf[-1].device

        H = torch.stack(self.H_buf, dim=0).to(torch.float32)
        T = torch.tensor(self.T_buf, dtype=torch.float32, device=device)

        X = self._build_design(T)
        lamI = self.lam * torch.eye(self.M + 1, device=device)
        XtX = X.T @ X + lamI

        try:
            L = torch.linalg.cholesky(XtX)
        except RuntimeError:
            jitter = 1e-5 * XtX.diag().mean()
            L = torch.linalg.cholesky(XtX + jitter * torch.eye(self.M + 1, device=device))

        XtH = X.T @ H
        coef = torch.cholesky_solve(XtH, L)

        tau_star = torch.tensor([self._taus(cnt)], dtype=torch.float32, device=device)
        x_star = self._build_design(tau_star)

        pred_cheb = (x_star @ coef).squeeze(0)

        if len(self.H_buf) >= 2:
            h_i = self.H_buf[-1].to(torch.float32)
            h_im1 = self.H_buf[-2].to(torch.float32)

            t_i = self.time_buf[-1]
            t_im1 = self.time_buf[-2]

            dt_last = t_i - t_im1
            k = (cnt - t_i) / dt_last if dt_last > 1e-8 else 1.0

            h_taylor = h_i + k * (h_i - h_im1)
        else:
            h_taylor = self.H_buf[-1].to(torch.float32)

        res = (1 - w) * h_taylor + w * pred_cheb
        return res.to(self.dtype).view(self.shape)

    def reset_buffers(self):
        self.H_buf.clear()
        self.T_buf.clear()
        self.time_buf.clear()


class SpectrumNode:
    @staticmethod
    def patch(model, steps, w, m, lam, window_size, flex_window, warmup_steps, stop_caching_step, *, hires=None, counts=None):
        """One wrapper per sampling job. Native Hires can reuse the same patcher."""
        patched = model.clone()
        previous = patched.model_options.get("model_function_wrapper")
        histories = OrderedDict()
        counts = counts if counts is not None else {"full": 0, "predicted": 0}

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

            # Batch splitting, composable prompts, refiners and experts must
            # never predict from another branch's output, even at the same size.
            key = (id(getattr(model_function, "__self__", model_function)), hr_steps is not None,
                   tuple(args.get("cond_or_uncond") or ()), tuple(opts.get("uuids") or ()),
                   x.shape, x.device, x.dtype, n)
            t = float(sigma.reshape(-1)[0]) if isinstance(sigma, torch.Tensor) else float(sigma)
            state = histories.pop(key, None)
            if state is None or t >= state[0]:
                count, cached, window = 0, 0, float(window_size)
                fit = FastChebyshevForecaster(m=m, lam=lam, steps=n)
            else:
                _, count, cached, window, fit = state
            if count >= stop:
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
            if len(histories) > 8:
                histories.popitem(last=False)
            return output

        patched.set_model_unet_function_wrapper(run)
        return patched

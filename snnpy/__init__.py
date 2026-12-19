"""
MIT License
Copyright (c) 2022 Stefan Güttel, Xinye Chen
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


from .snnpy import *

try:
    from .snnomp import SNN_DOUBLE, SNN_FLOAT
except ModuleNotFoundError as exc:
    if exc.name != __name__ + ".snnomp":
        raise
except ImportError as exc:
    # A compiled extension may be present without its BLAS or OpenMP runtime.
    import warnings as _warnings

    _warnings.warn(
        f"Cannot load snnpy.snnomp ({exc}). The Python API is still available.",
        RuntimeWarning,
        stacklevel=2,
    )

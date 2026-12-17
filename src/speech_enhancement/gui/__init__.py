"""Optional GUI package. DSP/core never import this module."""

# Trong stack Conda + pip Qt đã kiểm tra, Qt-first có thể nạp FreeType hệ thống
# trước FreeType của Matplotlib và gây raster overflow. Preload renderer native
# của Matplotlib trước Qt; không sửa thư viện hệ thống hoặc LD_LIBRARY_PATH.
import os

os.environ.setdefault("QT_API", "PySide6")
from matplotlib import ft2font as _ft2font

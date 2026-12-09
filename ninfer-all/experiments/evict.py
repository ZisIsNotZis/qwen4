#!/usr/bin/env python3
"""Drop page-cache pages of the given files (POSIX_FADV_DONTNEED) so the next benchmark
starts from a known cache state. Works unprivileged for files we can read."""
import os, sys
for p in sys.argv[1:]:
    fd = os.open(p, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)

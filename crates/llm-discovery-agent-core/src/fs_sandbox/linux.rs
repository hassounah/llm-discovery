//! Linux and Android: `openat2` with `BENEATH | NO_SYMLINKS | NO_MAGICLINKS`, `fstatfs` magic numbers and the
//! post-open real path from `/proc/self/fd`. Owner of the body: step 4 (a write adds `renameat_with` in
//! step 5).

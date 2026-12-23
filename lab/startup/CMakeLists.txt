# lab/startup - the engine start's allocation steps (device block, pinned tables, pinned snapshot pool): their times and
# whether the block's memset overlaps the host-side pinning (lever 38).
add_executable(lab_startup startup.cu)

# lab/dsmem - the cost of summing partial tiles across a 4-CTA cluster through DSMEM against L2 (docs/LEVERS.md 75).
add_executable(dsmem dsmem.cu)
target_compile_options(dsmem PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)

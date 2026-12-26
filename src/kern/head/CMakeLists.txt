# fp4_kern_head: the stage-1 output head of spec 07 (design A15) for 1..32 rows: full BF16 lm_head product through
# fp4_kern_prod, then argmax, log-sum-exp and top-k with log-probabilities per row.
# --fmad=false: the same contraction in every kernel (design A1, "Compiler").
find_package(CUDAToolkit REQUIRED)
if(NIBBLER_SM89)
    add_library(fp4_kern_head STATIC
        ../../kern_compat/sm89/head/head.cu ../../kern_compat/sm89/head/head2.cu
        ../../kern_compat/sm89/head/screen3_stub.cpp head.h head2.h)
else()
    add_library(fp4_kern_head STATIC head.cu head.h head2.cu head2.h screen3.cu)
endif()
target_link_libraries(fp4_kern_head PUBLIC fp4_kern_prod)
target_compile_options(fp4_kern_head PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)

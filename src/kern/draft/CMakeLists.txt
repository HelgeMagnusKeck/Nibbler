# fp4_kern_draft: the DFlash 2 drafter (spec 08 section 4) on the GPU: commit into the rings, block of 8 rows through
# 5 layers, candidates through fp4_kern_head, selector lattice and greedy walk. Products through fp4_kern_prod.
# --fmad=false: the same contraction in every kernel (design A1, "Compiler").
find_package(CUDAToolkit REQUIRED)
if(NIBBLER_SM89)
    add_library(fp4_kern_draft STATIC
        ../../kern_compat/sm89/draft/draft.cu ../../kern_compat/sm89/draft/rows.cu draft.h)
else()
    add_library(fp4_kern_draft STATIC draft.cu rows.cu draft.h)
endif()
target_link_libraries(fp4_kern_draft PUBLIC fp4_kern_head fp4_kern_prod)
target_compile_options(fp4_kern_draft PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)

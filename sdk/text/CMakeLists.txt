# What tokenizers have in common: byte-pair merging, UTF-8 checking and the UTF-8 stream. Standard library only.
add_library(nib_text STATIC bpe.cpp utf8.cpp bpe.h utf8.h hash.h)

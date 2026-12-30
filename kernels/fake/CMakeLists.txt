# The fake kernel: no GPU, no weights. It needs JSON to read requests and the SDK's tokenizer parts.
nibbler_kernel(fake SOURCES kernel.cpp front.cpp front.h engine.cpp engine.h LIBRARIES nib_json nib_text)

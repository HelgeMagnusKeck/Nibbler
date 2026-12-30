# The full fake kernel: no GPU, no weights, every ability of the interface.
nibbler_kernel(fake_full
    SOURCES kernel.cpp settings.cpp settings.h front.cpp front.h script.cpp script.h parser.cpp parser.h media.cpp media.h
            cache.cpp cache.h engine.cpp engine.h
    LIBRARIES nib_json nib_text)

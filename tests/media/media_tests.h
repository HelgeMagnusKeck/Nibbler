// media_tests.h - the parts of media_tests. Each prints what it checked.
#pragma once

#include <string>

namespace nibbler::media::test {

void test_inline();          // inline_tests.cpp: base64, data: URLs, eliding, the content hash
void test_pictures();        // decode_tests.cpp
void test_video();           // decode_tests.cpp
void test_programs();        // program_tests.cpp
void test_tool_pictures();   // attach_tests.cpp: the rewriting alone
void test_attach();          // attach_tests.cpp: the library

// What the program does when program_tests.cpp starts it as a child.
int run_child(int argc, char** argv);

// The folder this program's temporary files go to: its own, so that what is left there was left by the code under test.
const std::string& temp_folder();
size_t files_in_temp();

}  // namespace nibbler::media::test

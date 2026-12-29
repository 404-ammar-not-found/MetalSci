#pragma once
#include <string>

// Error messages for the C ABI, read back through metal_last_error().
// Every exported function clears the message on entry, so after a call it
// describes that call: empty on success or when a code carries no message.
namespace metalsci::capi {
inline std::string &last_error() {
  static thread_local std::string message;
  return message;
}

inline void clear_last_error() { last_error().clear(); }

// Record why the current call failed.
inline void record(const char *message) {
  try {
    last_error() = message;
  } catch (...) { // the result code still reports the failure
  }
}

// Record why the current call failed and return its result (an error code
// or nullptr).
template <class T> T fail(T result, const char *message) {
  record(message);
  return result;
}
} // namespace metalsci::capi

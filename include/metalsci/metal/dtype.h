#pragma once
#include <cstddef>

namespace metalsci {

// F32 scientific operations, I32 arithmetic and sparse indices; Bool stores one
// byte per mask element.
enum class DType { F32, I32, Bool, F16, BF16, I64 };

inline size_t dtype_size(DType dt) {
  switch (dt) {
  case DType::F32:
    return 4;
  case DType::I32:
    return 4;
  case DType::I64:
    return 8;
  case DType::Bool:
    return 1;
  case DType::F16:
  case DType::BF16:
    return 2;
  }
  return 0;
}

inline const char *dtype_name(DType dt) {
  switch (dt) {
  case DType::F32:
    return "f32";
  case DType::I32:
    return "i32";
  case DType::I64:
    return "i64";
  case DType::Bool:
    return "bool";
  case DType::F16:
    return "f16";
  case DType::BF16:
    return "bf16";
  }
  return "?";
}

} // namespace metalsci

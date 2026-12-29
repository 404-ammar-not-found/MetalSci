#pragma once
#include "metalsci/core/allocator.h"
namespace metalsci {
// Synchronous dispatches only. Keep leases until the dispatcher has completed.
StoragePool &workspace();
} // namespace metalsci

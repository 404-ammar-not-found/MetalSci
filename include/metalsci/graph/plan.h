#pragma once
#include "metalsci/metal/metal_buffer.h"
#include <memory>
#include <vector>

namespace metalsci::graph {
using Storage = std::shared_ptr<MetalBuffer>;
struct Step {
  Storage a, b, out;
  int op = 0;
  float scalar = 0;
};
struct Node {
  Step step;
  int rank = 0, flags = 0;
  int64_t left[16]{}, right[16]{}, offset = 0;
  int parameter_a = -1, parameter_b = -1;
};
struct Value {
  int64_t elements, lhs, rhs;
}; // -1 for external inputs
std::vector<int> assign_slots(const std::vector<Value> &values);
bool broadcast_shape(int na, const int64_t *a, int nb, const int64_t *b,
                     int64_t *out);

// A submitted job owns its storage until completion, even on early destruction.
class Event {
public:
  ~Event();
  void wait() const;

private:
  friend class Plan;
  struct Impl;
  explicit Event(std::unique_ptr<Impl>);
  std::unique_ptr<Impl> impl_;
};

// Fixed topology, dimensions supplied at replay. Axis -1 means no reduction.
class DynamicPlan {
public:
  DynamicPlan(int rank, bool product, int axis, bool mean);
  void run(Storage a, const Storage &b, const Storage &out, const int64_t *dims,
           int64_t k) const;

private:
  int rank_, axis_;
  bool product_, mean_;
};

class Plan {
public:
  explicit Plan(std::vector<Node> nodes);
  // Only for single-result expressions with private intermediate storage.
  static Plan expression(std::vector<Node> nodes);
  size_t size() const { return nodes_.size(); }
  Plan bind_parameters(const std::vector<Storage> &inputs) const;
  Plan bind(const std::vector<std::pair<Storage, Storage>> &inputs) const;
  std::shared_ptr<Event> submit(std::shared_ptr<Event> after = {}) const;
  void run() const;
  void repeat(Storage initial, Storage state, int64_t steps) const;

private:
  std::vector<Node> nodes_;
};
} // namespace metalsci::graph

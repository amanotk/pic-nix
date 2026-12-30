// -*- C++ -*-
///
/// @brief Check the decay rate of a magnetic field perturbation against theory
///
/// usage: hybrid_check_decay <history.txt> <energy> <rate> <rtol>
///
/// The perturbation has the magnetic energy <energy> at the start, in the units of the history,
/// and its amplitude has to decay at <rate> within the relative tolerance <rtol>. The rest of the
/// magnetic energy (the guide field) is constant.
///
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv)
{
  if (argc != 5) {
    std::fprintf(stderr, "usage: %s <history.txt> <energy> <rate> <rtol>\n", argv[0]);
    return 2;
  }
  const double energy = std::stod(argv[2]);
  const double rate   = std::stod(argv[3]);
  const double rtol   = std::stod(argv[4]);

  // columns: step, time, magnetic energy, ...
  std::ifstream       file(argv[1]);
  std::string         line;
  std::vector<double> time;
  std::vector<double> magnetic;
  while (std::getline(file, line)) {
    std::istringstream stream(line);
    double             step, t, b;
    if (stream >> step >> t >> b) {
      time.push_back(t);
      magnetic.push_back(b);
    }
  }
  if (time.size() < 2 || !(time.back() > time.front())) {
    std::fprintf(stderr, "%s has no time history\n", argv[1]);
    return 1;
  }

  const double ratio    = 1 + (magnetic.back() - magnetic.front()) / energy;
  const double measured = -0.5 * std::log(ratio) / (time.back() - time.front());
  std::printf("decay rate %.5f, theory %.5f\n", measured, rate);
  // false also for a rate that is not a number
  return std::abs(measured - rate) <= rtol * rate ? 0 : 1;
}

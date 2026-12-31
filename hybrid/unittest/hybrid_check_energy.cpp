// -*- C++ -*-
///
/// @brief Check the conservation of the total energy in a closed system
///
/// usage: hybrid_check_energy <history.txt> <time> <rtol>
///
/// The sum of all the energies has to stay within the relative tolerance <rtol> of the first one in
/// every row of the history, which has to reach at least <time>.
///
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

int main(int argc, char** argv)
{
  if (argc != 4) {
    std::fprintf(stderr, "usage: %s <history.txt> <time> <rtol>\n", argv[0]);
    return 2;
  }
  const double end_time = std::stod(argv[2]);
  const double rtol     = std::stod(argv[3]);

  // columns: step, time, energies ...
  std::ifstream file(argv[1]);
  std::string   line;
  int           rows  = 0;
  double        last  = 0;
  double        first = 0;
  double        error = 0;
  while (std::getline(file, line)) {
    std::istringstream stream(line);
    double             step, time, value;
    if (!(stream >> step >> time)) {
      continue; // comment
    }
    double energy = 0;
    while (stream >> value) {
      energy += value;
    }
    if (!stream.eof() || !std::isfinite(energy)) {
      std::fprintf(stderr, "%s has an invalid energy at time %g\n", argv[1], time);
      return 1;
    }
    if (rows++ == 0) {
      first = energy;
    }
    last  = time;
    error = std::max(error, std::abs(energy / first - 1));
  }
  if (rows < 2 || last < end_time) {
    std::fprintf(stderr, "%s ends at time %g before %g\n", argv[1], last, end_time);
    return 1;
  }

  std::printf("largest relative change of the total energy %.3e, limit %.3e\n", error, rtol);
  return error <= rtol ? 0 : 1;
}

// -*- C++ -*-
#ifndef _HYBRID_FIELD_DIAG_HPP_
#define _HYBRID_FIELD_DIAG_HPP_

#include "hybrid/diag/grid_diag.hpp"

namespace hybrid
{
///
/// Electromagnetic field at the cell centers (`field_cell`: Ex, Ey, Ez, Bx, By, Bz)
///
class FieldDiag : public HybridGridDiag
{
public:
  static constexpr const char* diag_name = "field";

protected:
  struct SelectFieldCell {
    auto& operator()(HybridPacker::chunk_data_type& data) const
    {
      return data.field_cell;
    }
  };

public:
  FieldDiag(PtrInterface interface) : HybridGridDiag(diag_name, interface)
  {
  }

  void operator()(nix::json& config) override
  {
    write_output(
        config, diag_name, [&](data_type& data, int decimate, size_t& disp, json& dataset) {
          write_dataset<ArrayPacker<SelectFieldCell>>(data, decimate, disp, dataset, "field_cell",
                                                      "cell-centered electromagnetic field",
                                                      {static_cast<int>(num_field_components)});
        });
  }
};
} // namespace hybrid

#endif

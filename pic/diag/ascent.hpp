// -*- C++ -*-
#ifndef _PIC_DIAG_ASCENT_HPP_
#define _PIC_DIAG_ASCENT_HPP_

#include "nix/diag/ascent/diagnostic.hpp"
#include "pic/diag/ascent/blueprint_builder.hpp"
#include "pic/pic_diag.hpp"

using AscentDiag = nix::AscentDiag<PicDiag, pic_ascent::BlueprintBuilder>;

#endif

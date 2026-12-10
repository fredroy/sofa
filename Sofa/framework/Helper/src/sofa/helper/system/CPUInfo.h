/******************************************************************************
*                 SOFA, Simulation Open-Framework Architecture                *
*                    (c) 2006 INRIA, USTL, UJF, CNRS, MGH                     *
*                                                                             *
* This program is free software; you can redistribute it and/or modify it     *
* under the terms of the GNU Lesser General Public License as published by    *
* the Free Software Foundation; either version 2.1 of the License, or (at     *
* your option) any later version.                                             *
*                                                                             *
* This program is distributed in the hope that it will be useful, but WITHOUT *
* ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or       *
* FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License *
* for more details.                                                           *
*                                                                             *
* You should have received a copy of the GNU Lesser General Public License    *
* along with this program. If not, see <http://www.gnu.org/licenses/>.        *
*******************************************************************************
* Authors: The SOFA Team and external contributors (see Authors.txt)          *
*                                                                             *
* Contact information: contact@sofa-framework.org                             *
******************************************************************************/
#pragma once

#include <sofa/helper/config.h>

namespace sofa::helper::system
{

/**
 * Return the number of physical performance cores of the system.
 *
 * On hybrid architectures (Apple Silicon, Intel Alder Lake and later, ARM big.LITTLE),
 * only the performance cores (P-cores) are counted: efficiency cores (E-cores) are
 * ignored. On homogeneous architectures, all the physical cores are counted.
 * In both cases, simultaneous multithreading (Hyper-Threading) siblings are not counted.
 *
 * If the topology cannot be queried, falls back to std::thread::hardware_concurrency().
 * The result is computed once, cached, and is always at least 1.
 */
SOFA_HELPER_API unsigned int getPerformanceCoreCount();

} // namespace sofa::helper::system

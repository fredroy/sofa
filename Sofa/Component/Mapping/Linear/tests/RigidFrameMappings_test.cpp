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
#include <sofa/component/mapping/linear/BarycentricMapping.h>
#include <sofa/component/mapping/linear/BarycentricMappingRigid.h>
#include <sofa/component/mapping/linear/BeamLinearMapping.h>
#include <sofa/component/mapping/linear/LineSetSkinningMapping.h>
#include <sofa/component/mapping/linear/TubularMapping.h>
#include <sofa/core/objectmodel/BaseObject.h>
#include <sofa/defaulttype/RigidTypes.h>
#include <sofa/defaulttype/VecTypes.h>
#include <sofa/testing/BaseTest.h>

namespace sofa
{

using defaulttype::Rigid3Types;
using defaulttype::Vec3Types;

template<class TMapping>
bool isMappingLinear()
{
    const auto mapping = core::objectmodel::New<TMapping>();
    return static_cast<const core::BaseMapping*>(mapping.get())->isLinear();
}

/// The Jacobian of a mapping from or to rigid frames depends on the orientations of the frames:
/// the mapping must not be declared linear
TEST(RigidFrameMappings, notLinear)
{
    EXPECT_FALSE((isMappingLinear<component::mapping::linear::BeamLinearMapping<Rigid3Types, Vec3Types> >()));
    EXPECT_FALSE((isMappingLinear<component::mapping::linear::LineSetSkinningMapping<Rigid3Types, Vec3Types> >()));
    EXPECT_FALSE((isMappingLinear<component::mapping::linear::TubularMapping<Rigid3Types, Vec3Types> >()));
    EXPECT_FALSE((isMappingLinear<component::mapping::linear::BarycentricMapping<Vec3Types, Rigid3Types> >()));
}

TEST(RigidFrameMappings, barycentricMappingBetweenPointsIsLinear)
{
    EXPECT_TRUE((isMappingLinear<component::mapping::linear::BarycentricMapping<Vec3Types, Vec3Types> >()));
}

}

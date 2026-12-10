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
#include <sofa/helper/system/CPUInfo.h>

#include <algorithm>
#include <thread>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <vector>
#elif defined(__linux__)
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#endif

namespace sofa::helper::system
{

namespace
{

#if defined(__APPLE__)

int readSysctlInt(const char* name)
{
    int value = 0;
    size_t size = sizeof(value);
    if (sysctlbyname(name, &value, &size, nullptr, 0) != 0)
    {
        return 0;
    }
    return value;
}

unsigned int queryPerformanceCoreCount()
{
    // perflevel0 is the highest performance level (P-cores on Apple Silicon).
    // It does not exist on Intel Macs, where all the physical cores are equivalent.
    if (const int pCores = readSysctlInt("hw.perflevel0.physicalcpu"); pCores > 0)
    {
        return static_cast<unsigned int>(pCores);
    }
    return static_cast<unsigned int>(std::max(0, readSysctlInt("hw.physicalcpu")));
}

#elif defined(_WIN32)

unsigned int queryPerformanceCoreCount()
{
    DWORD length = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || length == 0)
    {
        return 0;
    }

    std::vector<char> buffer(length);
    auto* info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, info, &length))
    {
        return 0;
    }

    // One entry per physical core. EfficiencyClass is higher for more performant
    // cores, and is 0 for all the cores on non-hybrid processors.
    std::vector<BYTE> coreClasses;
    for (DWORD offset = 0; offset < length;)
    {
        const auto* entry = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data() + offset);
        if (entry->Relationship == RelationProcessorCore)
        {
            coreClasses.push_back(entry->Processor.EfficiencyClass);
        }
        offset += entry->Size;
    }

    if (coreClasses.empty())
    {
        return 0;
    }
    const BYTE maxClass = *std::max_element(coreClasses.begin(), coreClasses.end());
    return static_cast<unsigned int>(std::count(coreClasses.begin(), coreClasses.end(), maxClass));
}

#elif defined(__linux__)

/// Parse a cpu list such as "0-7,16,18-19" into a set of cpu indices
std::set<int> parseCpuList(const std::string& list)
{
    std::set<int> cpus;
    std::stringstream ss(list);
    std::string range;
    while (std::getline(ss, range, ','))
    {
        if (range.empty() || range == "\n")
        {
            continue;
        }
        try
        {
            const auto dash = range.find('-');
            const int first = std::stoi(range.substr(0, dash));
            const int last = (dash == std::string::npos) ? first : std::stoi(range.substr(dash + 1));
            for (int cpu = first; cpu <= last; ++cpu)
            {
                cpus.insert(cpu);
            }
        }
        catch (...)
        {
            return {};
        }
    }
    return cpus;
}

bool readValue(const std::filesystem::path& path, long& value)
{
    std::ifstream file(path);
    return static_cast<bool>(file >> value);
}

unsigned int queryPerformanceCoreCount()
{
    namespace fs = std::filesystem;
    const fs::path cpuRoot{"/sys/devices/system/cpu"};

    // On Intel hybrid processors, the kernel exposes the logical cpus of the P-cores
    // through the "cpu_core" PMU (the E-cores are in "cpu_atom").
    std::set<int> pCoreCpus;
    if (std::ifstream file("/sys/devices/cpu_core/cpus"); file)
    {
        std::string list;
        std::getline(file, list);
        pCoreCpus = parseCpuList(list);
    }

    // physical core (package id, core id) -> capacity
    std::map<std::pair<long, long>, long> cores;

    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(cpuRoot, ec))
    {
        const std::string name = entry.path().filename().string();
        if (name.size() <= 3 || name.compare(0, 3, "cpu") != 0
            || name.find_first_not_of("0123456789", 3) != std::string::npos)
        {
            continue;
        }
        const int cpuIndex = std::stoi(name.substr(3));
        if (!pCoreCpus.empty() && pCoreCpus.count(cpuIndex) == 0)
        {
            continue;
        }

        long packageId = 0;
        long coreId = 0;
        if (!readValue(entry.path() / "topology" / "core_id", coreId))
        {
            continue; // offline cpu
        }
        readValue(entry.path() / "topology" / "physical_package_id", packageId);

        // On ARM big.LITTLE, cpu_capacity gives the relative performance of each core.
        long capacity = 0;
        readValue(entry.path() / "cpu_capacity", capacity);

        auto& coreCapacity = cores[{packageId, coreId}];
        coreCapacity = std::max(coreCapacity, capacity);
    }

    if (cores.empty())
    {
        return 0;
    }

    long maxCapacity = 0;
    for (const auto& [core, capacity] : cores)
    {
        maxCapacity = std::max(maxCapacity, capacity);
    }

    // Keep the cores at least half as performant as the fastest one: this excludes
    // the little cores, but keeps the intermediate tier of tri-cluster designs.
    // Without capacity information (maxCapacity == 0), all the cores are kept.
    return static_cast<unsigned int>(std::count_if(cores.begin(), cores.end(),
        [maxCapacity](const auto& core) { return 2 * core.second >= maxCapacity; }));
}

#else

unsigned int queryPerformanceCoreCount()
{
    return 0;
}

#endif

} // namespace

unsigned int getPerformanceCoreCount()
{
    static const unsigned int count = []
    {
        unsigned int nbCores = queryPerformanceCoreCount();
        if (nbCores == 0)
        {
            nbCores = std::thread::hardware_concurrency();
        }
        return std::max(1u, nbCores);
    }();
    return count;
}

} // namespace sofa::helper::system

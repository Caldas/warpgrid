#pragma once
// WarpGrid Windows Zero-SDK Dynamic Vulkan Loader (loads C:\Windows\System32\vulkan-1.dll at runtime).
// Active ONLY when compiled with -DWARPGRID_WIN32_DLOPEN_VULKAN on Windows (_WIN32):
// lets MinGW/Clang/MSVC build `warpgrid-win64.exe` with ZERO Vulkan SDK (.lib) installed!
#if defined(_WIN32) && defined(WARPGRID_WIN32_DLOPEN_VULKAN)

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include "../win32_compat.hpp"
#include <vulkan/vulkan.h>
#include <stdexcept>

namespace warpgrid::vulkan::win32_vk {

#define WG_VK_SYM_LIST(X) \
    X(vkAllocateCommandBuffers) \
    X(vkAllocateDescriptorSets) \
    X(vkAllocateMemory) \
    X(vkBeginCommandBuffer) \
    X(vkBindBufferMemory) \
    X(vkCmdBindDescriptorSets) \
    X(vkCmdBindPipeline) \
    X(vkCmdCopyBuffer) \
    X(vkCmdDispatch) \
    X(vkCmdPipelineBarrier) \
    X(vkCmdPushConstants) \
    X(vkCmdResetQueryPool) \
    X(vkCmdWriteTimestamp) \
    X(vkCreateBuffer) \
    X(vkCreateCommandPool) \
    X(vkCreateComputePipelines) \
    X(vkCreateDescriptorPool) \
    X(vkCreateDescriptorSetLayout) \
    X(vkCreateDevice) \
    X(vkCreateFence) \
    X(vkCreateInstance) \
    X(vkCreatePipelineLayout) \
    X(vkCreateQueryPool) \
    X(vkCreateShaderModule) \
    X(vkDestroyBuffer) \
    X(vkDestroyCommandPool) \
    X(vkDestroyDescriptorPool) \
    X(vkDestroyDescriptorSetLayout) \
    X(vkDestroyDevice) \
    X(vkDestroyFence) \
    X(vkDestroyInstance) \
    X(vkDestroyPipeline) \
    X(vkDestroyPipelineLayout) \
    X(vkDestroyQueryPool) \
    X(vkDestroyShaderModule) \
    X(vkDeviceWaitIdle) \
    X(vkEndCommandBuffer) \
    X(vkEnumerateDeviceExtensionProperties) \
    X(vkEnumerateInstanceExtensionProperties) \
    X(vkEnumerateInstanceLayerProperties) \
    X(vkEnumerateInstanceVersion) \
    X(vkEnumeratePhysicalDevices) \
    X(vkFreeCommandBuffers) \
    X(vkFreeMemory) \
    X(vkGetBufferMemoryRequirements) \
    X(vkGetDeviceQueue) \
    X(vkGetInstanceProcAddr) \
    X(vkGetPhysicalDeviceMemoryProperties) \
    X(vkGetPhysicalDeviceMemoryProperties2) \
    X(vkGetPhysicalDeviceProperties) \
    X(vkGetPhysicalDeviceProperties2) \
    X(vkGetPhysicalDeviceQueueFamilyProperties) \
    X(vkGetQueryPoolResults) \
    X(vkMapMemory) \
    X(vkQueueSubmit) \
    X(vkQueueWaitIdle) \
    X(vkResetCommandBuffer) \
    X(vkResetDescriptorPool) \
    X(vkResetFences) \
    X(vkUnmapMemory) \
    X(vkUpdateDescriptorSets) \
    X(vkWaitForFences)

struct Table {
#define WG_DECL(fn) PFN_##fn p_##fn = nullptr;
    WG_VK_SYM_LIST(WG_DECL)
#undef WG_DECL
    HMODULE dll = nullptr;

    Table() {
#ifndef LOAD_LIBRARY_SEARCH_SYSTEM32
#define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#endif
        dll = LoadLibraryExA("vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!dll) throw std::runtime_error("WarpGrid Vulkan: failed to load vulkan-1.dll (install GPU driver)");
#define WG_LOAD(fn) p_##fn = reinterpret_cast<PFN_##fn>(GetProcAddress(dll, #fn));
        WG_VK_SYM_LIST(WG_LOAD)
#undef WG_LOAD
#define WG_CHECK(fn) \
        if (std::strcmp(#fn, "vkEnumerateInstanceVersion") != 0 && !p_##fn) { \
            std::string sym = #fn; \
            FreeLibrary(dll); \
            dll = nullptr; \
            throw std::runtime_error("WarpGrid Vulkan: vulkan-1.dll missing required symbol " + sym); \
        }
        WG_VK_SYM_LIST(WG_CHECK)
#undef WG_CHECK
    }
};

inline Table& table() {
    static Table t;
    return t;
}

}  // namespace warpgrid::vulkan::win32_vk

// Transparent macros mapping every vk* call to the dynamically loaded vulkan-1.dll function pointer.
#define vkAllocateCommandBuffers warpgrid::vulkan::win32_vk::table().p_vkAllocateCommandBuffers
#define vkAllocateDescriptorSets warpgrid::vulkan::win32_vk::table().p_vkAllocateDescriptorSets
#define vkAllocateMemory warpgrid::vulkan::win32_vk::table().p_vkAllocateMemory
#define vkBeginCommandBuffer warpgrid::vulkan::win32_vk::table().p_vkBeginCommandBuffer
#define vkBindBufferMemory warpgrid::vulkan::win32_vk::table().p_vkBindBufferMemory
#define vkCmdBindDescriptorSets warpgrid::vulkan::win32_vk::table().p_vkCmdBindDescriptorSets
#define vkCmdBindPipeline warpgrid::vulkan::win32_vk::table().p_vkCmdBindPipeline
#define vkCmdCopyBuffer warpgrid::vulkan::win32_vk::table().p_vkCmdCopyBuffer
#define vkCmdDispatch warpgrid::vulkan::win32_vk::table().p_vkCmdDispatch
#define vkCmdPipelineBarrier warpgrid::vulkan::win32_vk::table().p_vkCmdPipelineBarrier
#define vkCmdPushConstants warpgrid::vulkan::win32_vk::table().p_vkCmdPushConstants
#define vkCmdResetQueryPool warpgrid::vulkan::win32_vk::table().p_vkCmdResetQueryPool
#define vkCmdWriteTimestamp warpgrid::vulkan::win32_vk::table().p_vkCmdWriteTimestamp
#define vkCreateBuffer warpgrid::vulkan::win32_vk::table().p_vkCreateBuffer
#define vkCreateCommandPool warpgrid::vulkan::win32_vk::table().p_vkCreateCommandPool
#define vkCreateComputePipelines warpgrid::vulkan::win32_vk::table().p_vkCreateComputePipelines
#define vkCreateDescriptorPool warpgrid::vulkan::win32_vk::table().p_vkCreateDescriptorPool
#define vkCreateDescriptorSetLayout warpgrid::vulkan::win32_vk::table().p_vkCreateDescriptorSetLayout
#define vkCreateDevice warpgrid::vulkan::win32_vk::table().p_vkCreateDevice
#define vkCreateFence warpgrid::vulkan::win32_vk::table().p_vkCreateFence
#define vkCreateInstance warpgrid::vulkan::win32_vk::table().p_vkCreateInstance
#define vkCreatePipelineLayout warpgrid::vulkan::win32_vk::table().p_vkCreatePipelineLayout
#define vkCreateQueryPool warpgrid::vulkan::win32_vk::table().p_vkCreateQueryPool
#define vkCreateShaderModule warpgrid::vulkan::win32_vk::table().p_vkCreateShaderModule
#define vkDestroyBuffer warpgrid::vulkan::win32_vk::table().p_vkDestroyBuffer
#define vkDestroyCommandPool warpgrid::vulkan::win32_vk::table().p_vkDestroyCommandPool
#define vkDestroyDescriptorPool warpgrid::vulkan::win32_vk::table().p_vkDestroyDescriptorPool
#define vkDestroyDescriptorSetLayout warpgrid::vulkan::win32_vk::table().p_vkDestroyDescriptorSetLayout
#define vkDestroyDevice warpgrid::vulkan::win32_vk::table().p_vkDestroyDevice
#define vkDestroyFence warpgrid::vulkan::win32_vk::table().p_vkDestroyFence
#define vkDestroyInstance warpgrid::vulkan::win32_vk::table().p_vkDestroyInstance
#define vkDestroyPipeline warpgrid::vulkan::win32_vk::table().p_vkDestroyPipeline
#define vkDestroyPipelineLayout warpgrid::vulkan::win32_vk::table().p_vkDestroyPipelineLayout
#define vkDestroyQueryPool warpgrid::vulkan::win32_vk::table().p_vkDestroyQueryPool
#define vkDestroyShaderModule warpgrid::vulkan::win32_vk::table().p_vkDestroyShaderModule
#define vkDeviceWaitIdle warpgrid::vulkan::win32_vk::table().p_vkDeviceWaitIdle
#define vkEndCommandBuffer warpgrid::vulkan::win32_vk::table().p_vkEndCommandBuffer
#define vkEnumerateDeviceExtensionProperties warpgrid::vulkan::win32_vk::table().p_vkEnumerateDeviceExtensionProperties
#define vkEnumerateInstanceExtensionProperties warpgrid::vulkan::win32_vk::table().p_vkEnumerateInstanceExtensionProperties
#define vkEnumerateInstanceLayerProperties warpgrid::vulkan::win32_vk::table().p_vkEnumerateInstanceLayerProperties
#define vkEnumerateInstanceVersion warpgrid::vulkan::win32_vk::table().p_vkEnumerateInstanceVersion
#define vkEnumeratePhysicalDevices warpgrid::vulkan::win32_vk::table().p_vkEnumeratePhysicalDevices
#define vkFreeCommandBuffers warpgrid::vulkan::win32_vk::table().p_vkFreeCommandBuffers
#define vkFreeMemory warpgrid::vulkan::win32_vk::table().p_vkFreeMemory
#define vkGetBufferMemoryRequirements warpgrid::vulkan::win32_vk::table().p_vkGetBufferMemoryRequirements
#define vkGetDeviceQueue warpgrid::vulkan::win32_vk::table().p_vkGetDeviceQueue
#define vkGetInstanceProcAddr warpgrid::vulkan::win32_vk::table().p_vkGetInstanceProcAddr
#define vkGetPhysicalDeviceMemoryProperties warpgrid::vulkan::win32_vk::table().p_vkGetPhysicalDeviceMemoryProperties
#define vkGetPhysicalDeviceMemoryProperties2 warpgrid::vulkan::win32_vk::table().p_vkGetPhysicalDeviceMemoryProperties2
#define vkGetPhysicalDeviceProperties warpgrid::vulkan::win32_vk::table().p_vkGetPhysicalDeviceProperties
#define vkGetPhysicalDeviceProperties2 warpgrid::vulkan::win32_vk::table().p_vkGetPhysicalDeviceProperties2
#define vkGetPhysicalDeviceQueueFamilyProperties warpgrid::vulkan::win32_vk::table().p_vkGetPhysicalDeviceQueueFamilyProperties
#define vkGetQueryPoolResults warpgrid::vulkan::win32_vk::table().p_vkGetQueryPoolResults
#define vkMapMemory warpgrid::vulkan::win32_vk::table().p_vkMapMemory
#define vkQueueSubmit warpgrid::vulkan::win32_vk::table().p_vkQueueSubmit
#define vkQueueWaitIdle warpgrid::vulkan::win32_vk::table().p_vkQueueWaitIdle
#define vkResetCommandBuffer warpgrid::vulkan::win32_vk::table().p_vkResetCommandBuffer
#define vkResetDescriptorPool warpgrid::vulkan::win32_vk::table().p_vkResetDescriptorPool
#define vkResetFences warpgrid::vulkan::win32_vk::table().p_vkResetFences
#define vkUnmapMemory warpgrid::vulkan::win32_vk::table().p_vkUnmapMemory
#define vkUpdateDescriptorSets warpgrid::vulkan::win32_vk::table().p_vkUpdateDescriptorSets
#define vkWaitForFences warpgrid::vulkan::win32_vk::table().p_vkWaitForFences

#endif  // _WIN32 && WARPGRID_WIN32_DLOPEN_VULKAN

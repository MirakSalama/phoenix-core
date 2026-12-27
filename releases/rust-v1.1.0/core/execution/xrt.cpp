// Only the XRT C++ ABI and exception translation live here.
#define NOMINMAX
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_xclbin.h>
#include <chrono>
#include <cstdio>
#include <memory>
#include <vector>
#include <stdexcept>

namespace {
thread_local char detail[512];
void error(const char* msg) { std::snprintf(detail, sizeof(detail), "%s", msg); }
struct Resources {
    xrt::device device{0};
    xrt::xclbin image;
    xrt::hw_context context;
    xrt::kernel kernel;
    xrt::bo instructions;
    std::vector<xrt::bo> buffers;
    xrt::run run; // destroyed before buffers and context
    explicit Resources(const Resources& src) : device(src.device), image(src.image),
        context(src.context), kernel(src.kernel) {}
    explicit Resources(const char* file) : image(std::string(file)) {
        auto name = device.get_info<xrt::info::device::name>();
        if (name.find("Phoenix")==std::string::npos && name.find("Hawk")==std::string::npos)
            throw std::runtime_error("Expected Phoenix or Hawk NPU");
        device.register_xclbin(image);
        context = xrt::hw_context(device, image.get_uuid());
        kernel = xrt::kernel(context, "MLIR_AIE");
    }
};
}
#define ON_ERROR(value) catch(const std::exception& e){ error(e.what()); return value; } catch(...){error("Unknown XRT exception");return value;}
extern "C" {
const char* px_detail() noexcept { return detail; }
Resources* px_open(Resources* parent, const char* file, const void* code, uint32_t bytes,
                   const size_t* sizes, size_t n, void** maps) noexcept try {
    auto p = parent ? std::make_unique<Resources>(*parent) : std::make_unique<Resources>(file);
    p->instructions = xrt::bo(p->device,bytes,xrt::bo::flags::cacheable,p->kernel.group_id(1));
    p->instructions.write(code,bytes,0);
    p->instructions.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    p->run = xrt::run(p->kernel);
    p->run.set_arg(0,uint32_t{3});
    p->run.set_arg(1,p->instructions);
    p->run.set_arg(2,bytes);
    p->buffers.reserve(n);
    for(size_t i=0;i<n;++i) {
        auto& bo = p->buffers.emplace_back(p->device,sizes[i],xrt::bo::flags::host_only,0);
        maps[i]=bo.map<void*>();
        if (!maps[i]) throw std::runtime_error("Buffer map failed");
        p->run.set_arg(static_cast<int>(3+i),bo);
    }
    return p.release();
} ON_ERROR(nullptr)
int px_view(Resources* p, size_t arg, Resources* source, size_t index, size_t offset, size_t len) noexcept try {
    auto& own = p->buffers.at(arg);
    if (source) {
        auto& parent = source->buffers.at(index);
        xrt::bo view(parent, len, offset);
        p->run.set_arg(static_cast<int>(3+arg),view);
    } else p->run.set_arg(static_cast<int>(3+arg),own);
    return 0;
} ON_ERROR(-1)
int px_swap(Resources* p, size_t a, size_t b) noexcept try {
    std::swap(p->buffers.at(a),p->buffers.at(b));
    p->run.set_arg(static_cast<int>(3+a),p->buffers[a]);
    p->run.set_arg(static_cast<int>(3+b),p->buffers[b]);
    return 0;
} ON_ERROR(-1)
int px_sync(Resources* p, size_t i, int read, size_t offset, size_t size) noexcept try {
    p->buffers.at(i).sync(read ? XCL_BO_SYNC_BO_FROM_DEVICE : XCL_BO_SYNC_BO_TO_DEVICE,size,offset);
    return 0;
} ON_ERROR(-1)
int px_start(Resources* p) noexcept try { p->run.start(); return 0; } ON_ERROR(-1)
int px_wait(Resources* p, unsigned ms) noexcept try {
    auto state = p->run.wait(std::chrono::milliseconds(ms));
    if (state == ERT_CMD_STATE_COMPLETED) return 0;
    if (state == ERT_CMD_STATE_TIMEOUT) {
        error("NPU wait timed out");
        return 1;
    }
    std::snprintf(detail,sizeof(detail),"NPU command state %d",int(state));
    return -1;
} ON_ERROR(-1)
int px_drain(Resources* p) noexcept try {
    auto state = p->run.abort();
    return state == ERT_CMD_STATE_COMPLETED || state == ERT_CMD_STATE_ABORT ? 0 : -1;
} ON_ERROR(-1)
void px_close(Resources* p) noexcept { delete p; }
}

#include "execution.hpp"

#include <initializer_list>

namespace dsdecompx::cuda {

ExecutionState::ExecutionState(bool reuse_buffers)
    : pack_ready(cudaEventDisableTiming),
      unpack_ready(cudaEventDisableTiming) {
    for (DeviceBuffer* buffer : {&device_send, &device_receive, &device_counts, &device_offsets,
                                 &reverse_send, &reverse_receive, &field_send, &field_receive,
                                 &halo_source_indices, &halo_masks, &halo_block_offsets, &scan_temporary,
                                 &migration_destinations, &migration_sorted_destinations,
                                 &migration_indices, &migration_sorted_indices, &migration_temporary,
                                 &domain_cuts})
        buffer->set_reuse(reuse_buffers);
}

std::uint64_t ExecutionState::reallocations() const noexcept {
    return device_send.reallocations()+device_receive.reallocations()+
        device_counts.reallocations()+device_offsets.reallocations()+
        reverse_send.reallocations()+reverse_receive.reallocations()+
        field_send.reallocations()+field_receive.reallocations()+
        halo_source_indices.reallocations()+halo_masks.reallocations()+
        halo_block_offsets.reallocations()+scan_temporary.reallocations()+
        migration_destinations.reallocations()+
        migration_sorted_destinations.reallocations()+
        migration_indices.reallocations()+migration_sorted_indices.reallocations()+
        migration_temporary.reallocations()+
        domain_cuts.reallocations()+host_counts.reallocations();
}

std::size_t ExecutionState::communication_capacity() const noexcept {
    return device_send.capacity()+device_receive.capacity()+
        device_counts.capacity()+device_offsets.capacity()+
        reverse_send.capacity()+reverse_receive.capacity()+
        field_send.capacity()+field_receive.capacity()+
        halo_source_indices.capacity()+halo_masks.capacity()+
        halo_block_offsets.capacity()+scan_temporary.capacity()+
        migration_destinations.capacity()+migration_sorted_destinations.capacity()+
        migration_indices.capacity()+migration_sorted_indices.capacity()+
        migration_temporary.capacity()+
        domain_cuts.capacity()+host_counts.capacity();
}

} // namespace dsdecompx::cuda

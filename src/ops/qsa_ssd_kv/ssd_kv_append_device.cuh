#pragma once

__device__ __forceinline__ int qsa_ssd_append_block(
    ninfer::ops::QsaSsdHotMap map, int b, std::uint32_t first_off, std::uint32_t last_off,
    int first_pos, const int* reserved, int reserved_count, int& next_reserved) {
    int slot = load_i(&map.table[b]);
    if (slot < 0) {
        if (first_off != 0) {
            printf("[append] error4 block %d off %u pos %d\n", b, first_off, first_pos);
            store_i(&map.control[ninfer::ops::kQsaSsdError], 4);
            return -1;
        }
        if (next_reserved >= reserved_count) {
            printf("[append] error1 block %d pos %d reserved %d\n", b, first_pos, reserved_count);
            store_i(&map.control[ninfer::ops::kQsaSsdError], 1);
            return -1;
        }
        slot = reserved[next_reserved++];
        store_i(&map.slot_block[slot], b);
        store_u(&map.slot_dirty[slot], 1u);
        store_u(&map.slot_complete[slot], 0u);
        store_u(&map.slot_high[slot], last_off);
        store_u(&map.slot_busy[slot], 1u);
        store_u(&map.slot_gen[slot], load_u(&map.slot_gen[slot]) + 1u);
        store_i(&map.table[b], slot);
        store_u(&map.slot_visited[slot], 0u);
        store_i(&map.slot_prev[slot], -1);
        const int sieve_head = load_i(&map.control[ninfer::ops::kQsaSsdSieveHead]);
        store_i(&map.slot_next[slot], sieve_head);
        if (sieve_head >= 0) {
            store_i(&map.slot_prev[sieve_head], slot);
        } else {
            store_i(&map.control[ninfer::ops::kQsaSsdSieveTail], slot);
        }
        store_i(&map.control[ninfer::ops::kQsaSsdSieveHead], slot);
        const int frontier = load_i(&map.control[ninfer::ops::kQsaSsdFrontierBlock]);
        if (b > frontier) { store_i(&map.control[ninfer::ops::kQsaSsdFrontierBlock], b); }
        return slot;
    }
    store_u(&map.slot_dirty[slot], 1u);
    store_u(&map.slot_busy[slot], 1u);
    store_u(&map.slot_gen[slot], load_u(&map.slot_gen[slot]) + 1u);
    store_u(&map.slot_visited[slot], 1u);
    if (last_off > load_u(&map.slot_high[slot])) {
        store_u(&map.slot_high[slot], last_off);
    }
    return slot;
}

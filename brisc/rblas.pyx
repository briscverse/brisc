# Makes R's dnrm2 deterministic, for `Pseudobulk.de()`.
#
# MKL 2026.2's dnrm2 (the BLAS's Euclidean norm) gives results that depend on
# the input's alignment in memory, so limma's results are not reproducible
# under MKL: R's LINPACK QR decomposition (dqrdc2, used by lm.fit(), lm.wfit()
# and qr(), and thus by voom() and lmFit()) calls dnrm2 on vectors whose
# alignment depends on the state of R's heap. MKL's conditional numerical
# reproducibility mode fixes this, but can only be enabled before MKL
# initializes, i.e. before numpy is imported. Instead, `patch_r_dnrm2()`
# redirects libR's calls to dnrm2 to a deterministic implementation, by
# overwriting libR's entry for dnrm2 in its global offset table (Linux), symbol
# pointer table (macOS) or import address table (Windows). Calls to dnrm2 from
# anywhere else, including MKL's own LAPACK routines and numpy/scipy, are
# unaffected. MKL only supports x86-64, so on other architectures,
# `patch_r_dnrm2()` does nothing.

cdef extern from * nogil:
    """
    #include <cmath>
    #include <cstdint>
    #include <cstring>
    #include <mutex>

    // The Euclidean norm, computed as by the reference BLAS's dnrm2 (before
    // LAPACK 3.10), with Fortran's calling convention. Rescaling as it goes
    // avoids overflow and underflow, and makes each iteration depend on the
    // last, so the compiler can't vectorize the loop and reorder the sum.
    [[maybe_unused]] static double dnrm2(const int* n, const double* x,
                                         const int* incx) {
        if (*incx < 1) return 0;
        double scale = 0, ssq = 1;
        for (int i = 0; i < *n; i++, x += *incx) {
            const double absxi = std::fabs(*x);
            if (absxi > scale) {
                ssq = 1 + ssq * (scale / absxi) * (scale / absxi);
                scale = absxi;
            } else if (absxi > 0) {
                ssq += (absxi / scale) * (absxi / scale);
            }
        }
        return scale * std::sqrt(ssq);
    }

    #if (defined(__linux__) || defined(__APPLE__)) && defined(__x86_64__)
    #include <sys/mman.h>
    #include <unistd.h>

    // Point a slot at dnrm2. If the dynamic linker made the slot's page
    // read-only after filling it in, make it writable for the duration.
    static void patch_slot(void** slot, bool read_only) {
        const uintptr_t page_size = (uintptr_t) sysconf(_SC_PAGESIZE);
        void* page = (void*) ((uintptr_t) slot & ~(page_size - 1));
        if (read_only) mprotect(page, page_size, PROT_READ | PROT_WRITE);
        *slot = (void*) dnrm2;
        if (read_only) mprotect(page, page_size, PROT_READ);
    }

    static bool ends_with(const char* string, const char* suffix) {
        const size_t n = strlen(string), m = strlen(suffix);
        return n >= m && strcmp(string + n - m, suffix) == 0;
    }
    #endif

    #if defined(__linux__) && defined(__x86_64__)
    #include <link.h>

    static int patch_object(struct dl_phdr_info* info, size_t, void*) {
        if (!info->dlpi_name || !ends_with(info->dlpi_name, "/libR.so"))
            return 0;
        const ElfW(Addr) base = info->dlpi_addr;
        const ElfW(Dyn)* dyn = NULL;
        uintptr_t relro_start = 0, relro_end = 0;
        const uintptr_t page_size = (uintptr_t) sysconf(_SC_PAGESIZE);
        for (int i = 0; i < info->dlpi_phnum; i++) {
            const ElfW(Phdr)* phdr = &info->dlpi_phdr[i];
            if (phdr->p_type == PT_DYNAMIC)
                dyn = (const ElfW(Dyn)*) (base + phdr->p_vaddr);
            else if (phdr->p_type == PT_GNU_RELRO) {
                // The dynamic linker makes these pages read-only after
                // relocation, rounding the end of the segment down
                relro_start = (base + phdr->p_vaddr) & ~(page_size - 1);
                relro_end = (base + phdr->p_vaddr + phdr->p_memsz) &
                    ~(page_size - 1);
            }
        }
        if (!dyn) return 1;
        const ElfW(Sym)* symtab = NULL;
        const char* strtab = NULL;
        const ElfW(Rela)* tables[2] = {NULL, NULL};
        size_t sizes[2] = {0, 0};
        for (; dyn->d_tag != DT_NULL; dyn++) {
            // glibc stores these as absolute addresses, musl as offsets
            uintptr_t ptr = dyn->d_un.d_ptr;
            if (ptr < base) ptr += base;
            switch (dyn->d_tag) {
                case DT_SYMTAB: symtab = (const ElfW(Sym)*) ptr; break;
                case DT_STRTAB: strtab = (const char*) ptr; break;
                case DT_RELA: tables[0] = (const ElfW(Rela)*) ptr; break;
                case DT_RELASZ: sizes[0] = dyn->d_un.d_val; break;
                case DT_JMPREL: tables[1] = (const ElfW(Rela)*) ptr; break;
                case DT_PLTRELSZ: sizes[1] = dyn->d_un.d_val; break;
                default: break;
            }
        }
        if (!symtab || !strtab) return 1;
        for (int t = 0; t < 2; t++) {
            if (!tables[t]) continue;
            for (size_t k = 0; k < sizes[t] / sizeof(ElfW(Rela)); k++) {
                const ElfW(Rela)* rela = &tables[t][k];
                const unsigned long type = ELF64_R_TYPE(rela->r_info);
                if (type != R_X86_64_GLOB_DAT && type != R_X86_64_JUMP_SLOT)
                    continue;
                const ElfW(Sym)* sym = &symtab[ELF64_R_SYM(rela->r_info)];
                if (strcmp(strtab + sym->st_name, "dnrm2_") != 0) continue;
                const uintptr_t slot = base + rela->r_offset;
                patch_slot((void**) slot,
                           slot >= relro_start && slot < relro_end);
            }
        }
        return 1;
    }

    static void patch() {
        dl_iterate_phdr(patch_object, NULL);
    }

    #elif defined(__APPLE__) && defined(__x86_64__)
    #include <mach-o/dyld.h>
    #include <mach-o/loader.h>
    #include <mach-o/nlist.h>

    static bool is_segment(const struct segment_command_64* segment,
                           const char* name) {
        return strncmp(segment->segname, name, sizeof(segment->segname)) == 0;
    }

    static void patch() {
        for (uint32_t image = 0; image < _dyld_image_count(); image++) {
            const char* name = _dyld_get_image_name(image);
            if (!name || !ends_with(name, "/libR.dylib")) continue;
            const uintptr_t slide =
                (uintptr_t) _dyld_get_image_vmaddr_slide(image);
            const struct mach_header_64* header =
                (const struct mach_header_64*) _dyld_get_image_header(image);
            // Find the symbol table and indirect symbol table, which are in
            // the __LINKEDIT segment
            const struct symtab_command* symtab_command = NULL;
            const struct dysymtab_command* dysymtab_command = NULL;
            const struct segment_command_64* linkedit = NULL;
            const struct load_command* command =
                (const struct load_command*) (header + 1);
            for (uint32_t i = 0; i < header->ncmds; i++) {
                if (command->cmd == LC_SYMTAB)
                    symtab_command = (const struct symtab_command*) command;
                else if (command->cmd == LC_DYSYMTAB)
                    dysymtab_command =
                        (const struct dysymtab_command*) command;
                else if (command->cmd == LC_SEGMENT_64 && is_segment(
                        (const struct segment_command_64*) command,
                        SEG_LINKEDIT))
                    linkedit = (const struct segment_command_64*) command;
                command = (const struct load_command*)
                    ((const char*) command + command->cmdsize);
            }
            if (!symtab_command || !dysymtab_command || !linkedit) return;
            const uintptr_t linkedit_base =
                slide + linkedit->vmaddr - linkedit->fileoff;
            const struct nlist_64* symtab = (const struct nlist_64*)
                (linkedit_base + symtab_command->symoff);
            const char* strtab =
                (const char*) (linkedit_base + symtab_command->stroff);
            const uint32_t* indirect_symtab = (const uint32_t*)
                (linkedit_base + dysymtab_command->indirectsymoff);
            // Patch every symbol pointer that the indirect symbol table maps
            // to dnrm2. The dynamic linker makes __DATA_CONST read-only after
            // filling it in.
            command = (const struct load_command*) (header + 1);
            for (uint32_t i = 0; i < header->ncmds; i++) {
                if (command->cmd == LC_SEGMENT_64) {
                    const struct segment_command_64* segment =
                        (const struct segment_command_64*) command;
                    const struct section_64* sections =
                        (const struct section_64*) (segment + 1);
                    for (uint32_t j = 0; j < segment->nsects; j++) {
                        const uint32_t type = sections[j].flags & SECTION_TYPE;
                        if (type != S_LAZY_SYMBOL_POINTERS &&
                                type != S_NON_LAZY_SYMBOL_POINTERS)
                            continue;
                        const uint32_t* indices =
                            indirect_symtab + sections[j].reserved1;
                        void** slots = (void**) (slide + sections[j].addr);
                        for (uint64_t k = 0;
                             k < sections[j].size / sizeof(void*); k++) {
                            if (indices[k] & (INDIRECT_SYMBOL_LOCAL |
                                              INDIRECT_SYMBOL_ABS))
                                continue;
                            if (strcmp(strtab +
                                       symtab[indices[k]].n_un.n_strx,
                                       "_dnrm2_") == 0)
                                patch_slot(&slots[k], is_segment(
                                    segment, "__DATA_CONST"));
                        }
                    }
                }
                command = (const struct load_command*)
                    ((const char*) command + command->cmdsize);
            }
            return;
        }
    }

    #elif defined(_WIN32) && defined(_M_X64)
    #define WIN32_LEAN_AND_MEAN
    #define NOMINMAX
    #include <windows.h>

    static void patch() {
        BYTE* base = (BYTE*) GetModuleHandleA("R.dll");
        if (!base) return;
        const IMAGE_NT_HEADERS* nt = (const IMAGE_NT_HEADERS*)
            (base + ((const IMAGE_DOS_HEADER*) base)->e_lfanew);
        const IMAGE_DATA_DIRECTORY directory =
            nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
        if (!directory.VirtualAddress) return;
        for (const IMAGE_IMPORT_DESCRIPTOR* descriptor =
                (const IMAGE_IMPORT_DESCRIPTOR*)
                (base + directory.VirtualAddress);
             descriptor->Name; descriptor++) {
            const IMAGE_THUNK_DATA* names = (const IMAGE_THUNK_DATA*)
                (base + (descriptor->OriginalFirstThunk ?
                         descriptor->OriginalFirstThunk :
                         descriptor->FirstThunk));
            IMAGE_THUNK_DATA* addresses =
                (IMAGE_THUNK_DATA*) (base + descriptor->FirstThunk);
            for (; names->u1.AddressOfData; names++, addresses++) {
                if (IMAGE_SNAP_BY_ORDINAL(names->u1.Ordinal)) continue;
                const IMAGE_IMPORT_BY_NAME* import =
                    (const IMAGE_IMPORT_BY_NAME*)
                    (base + names->u1.AddressOfData);
                if (strcmp((const char*) import->Name, "dnrm2_") != 0)
                    continue;
                // The import address table may be read-only
                void** slot = (void**) &addresses->u1.Function;
                DWORD protection;
                VirtualProtect(slot, sizeof(void*), PAGE_READWRITE,
                               &protection);
                *slot = (void*) dnrm2;
                VirtualProtect(slot, sizeof(void*), protection, &protection);
            }
        }
    }

    #else
    static void patch() {}
    #endif

    // Patch only once, so that concurrent calls can't race to change the
    // slots' memory protection
    static void patch_once() {
        static std::once_flag patched;
        std::call_once(patched, patch);
    }
    """
    void patch_once() noexcept


def patch_r_dnrm2() -> None:
    """
    Redirect libR's calls to dnrm2 to a deterministic implementation, for the
    rest of the session. R must already be loaded. Only the first call does
    anything.
    """
    patch_once()

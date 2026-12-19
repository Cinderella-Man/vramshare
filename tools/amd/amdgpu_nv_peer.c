// SPDX-License-Identifier: GPL-2.0
/*
 * amdgpu_nv_peer: amdgpu hands its VRAM to NVIDIA GPUs that import its dma-bufs (VRAMShare, docs/amd.md).
 *
 * amdgpu gives a dma-buf importer the buffer's VRAM (DMA addresses in its BAR, no struct pages) only when the
 * attachment says peer2peer. Only a dynamic importer can say so (dma_buf_dynamic_attach() with allow_peer2peer, a
 * GPL-only API). NVIDIA's nvidia-drm attaches the static way (drm_gem_prime_import), so amdgpu moves the buffer to
 * system memory (GTT) and hands that out. nvidia-drm and nvidia.ko use only the DMA addresses of what they import
 * (nv_drm_gem_prime_import_sg_table -> nv_register_sgt), so they can take VRAM as it is.
 *
 * This module marks static attachments from NVIDIA PCI devices as peer2peer just before amdgpu's attach callback
 * runs. amdgpu's own checks in that callback still apply and clear the flag again where P2P is not possible
 * (pci_p2pdma_distance() between the two devices, GFX12 DCC surfaces). With every attachment peer2peer, amdgpu pins
 * the buffer in CPU-visible VRAM when the static importer maps it (amdgpu_dma_buf_pin, CONFIG_DMABUF_MOVE_NOTIFY)
 * and maps it with amdgpu_vram_mgr_alloc_sgt(). Nothing on the NVIDIA side changes, and no GPL-only function is
 * used outside GPL code.
 *
 * It does what a two-line change in amdgpu_dma_buf_attach() behind a module option would do, without rebuilding
 * amdgpu: a kprobe on amdgpu_dma_buf_attach() (static, but its address is taken for amdgpu_dmabuf_ops, so it is
 * never inlined). amdgpu must be loaded first.
 *
 * The other direction, an AMD card writing into an NVIDIA card's VRAM (a dma-buf nvidia-drm exported, imported by
 * amdgpu/KFD): KFD maps an import without its COHERENT/UNCACHED flags, so on GFX10/11 the pages get MTYPE NC and the
 * AMD card's L2 (write-back) keeps its writes, which reach the NVIDIA card in eviction order, after the flag that
 * says they are there (found with an RX 6800, gfx1030; the RX 400/500 have no per-page cache type). A kretprobe on
 * gmc_v10_0_get_vm_pte / gmc_v11_0_get_vm_pte / gmc_v12_0_get_vm_pte(adev, vm, bo, vm_flags, *flags) sets MTYPE UC
 * (GFX10/11: bits 48-50; GFX12, the RX 9000 and Radeon AI PRO R9700: bits 54-55) in the PTE flags of
 * buffers that nvidia_drm exported. amdgpu_bo's offset of its ttm_buffer_object is private: the build reads it
 * from the running kernel's BTF (gen-offsets.sh, pahole) into amdgpu_offsets.h, with whether each of the three
 * functions takes those five arguments on this kernel (before kernel 7.0 they took (adev, mapping, flags)): a function
 * gets its hook only if it does. /sys/module/amdgpu_nv_peer/parameters/uncached_hooks says which generations have
 * it (1 GFX10, 2 GFX11, 4 GFX12); VRAMShare's NCCL bridge reads it before it lets the AMD card write into NVIDIA VRAM.
 *
 * Build: make (in this folder)     Load: sudo insmod amdgpu_nv_peer.ko     Unload: sudo rmmod amdgpu_nv_peer
 */
#include <drm/drm_gem.h>
#include <drm/ttm/ttm_bo.h>
#include <linux/atomic.h>
#include <linux/dma-buf.h>
#include <linux/kprobes.h>
#include <linux/module.h>
#include <linux/pci.h>
#include <linux/string.h>

#include "amdgpu_offsets.h"
#ifndef AMDGPU_PTE_HOOK_V10 /* an amdgpu_offsets.h from before the argument check: no hook */
#define AMDGPU_PTE_HOOK_V10 0
#define AMDGPU_PTE_HOOK_V11 0
#define AMDGPU_PTE_HOOK_V12 0
#endif

static atomic_t marked = ATOMIC_INIT(0);
static atomic_t uncached = ATOMIC_INIT(0);

static int amdgpu_nv_peer_pre(struct kprobe *p, struct pt_regs *regs)
{
	/* amdgpu_dma_buf_attach(struct dma_buf *dmabuf, struct dma_buf_attachment *attach) */
	struct dma_buf_attachment *attach = (void *)regs_get_kernel_argument(regs, 1);
	struct pci_dev *pdev;

	if (!attach || !attach->dev || attach->importer_ops || !dev_is_pci(attach->dev))
		return 0; /* dynamic importers declare peer2peer themselves */
	pdev = to_pci_dev(attach->dev);
	if (pdev->vendor != PCI_VENDOR_ID_NVIDIA)
		return 0;
	attach->peer2peer = true;
	if (atomic_inc_return(&marked) <= 16)
		pr_info("amdgpu_nv_peer: %zu-byte dma-buf: static attach from NVIDIA %s marked peer2peer\n",
			attach->dmabuf ? attach->dmabuf->size : 0, pci_name(pdev));
	return 0;
}

static struct kprobe amdgpu_nv_peer_kp = {
	.symbol_name = "amdgpu_dma_buf_attach",
	.pre_handler = amdgpu_nv_peer_pre,
};

#define PTE_MTYPE_NV10_SHIFT 48 /* AMDGPU_PTE_MTYPE_NV10, GFX10 and GFX11 */
#define PTE_MTYPE_NV10_MASK (7ULL << PTE_MTYPE_NV10_SHIFT)
#define PTE_MTYPE_GFX12_SHIFT 54 /* AMDGPU_PTE_MTYPE_GFX12, GFX12 (RX 9000, Radeon AI PRO R9700): two bits */
#define PTE_MTYPE_GFX12_MASK (3ULL << PTE_MTYPE_GFX12_SHIFT)
#define MTYPE_UC 3ULL /* the same value in GFX10, GFX11 and GFX12's MTYPE enums */

/* Is this amdgpu_bo an import of a dma-buf that nvidia_drm exported? */
static bool nv_import(void *bo)
{
	struct ttm_buffer_object *tbo = (void *)((char *)bo + (AMDGPU_BO_TBO_OFFSET < 0 ? 0 : AMDGPU_BO_TBO_OFFSET));
	struct drm_gem_object *obj = &tbo->base;
	struct dma_buf *db = NULL;

	if (obj->import_attach)
		db = obj->import_attach->dmabuf;
	return db && db->owner && !strcmp(module_name(db->owner), "nvidia_drm");
}

struct pte_call {
	u64 *flags;
};

static int nv_pte_entry(struct kretprobe_instance *ri, struct pt_regs *regs)
{
	/* gmc_v1x_0_get_vm_pte(adev, vm, bo, vm_flags, u64 *flags) */
	struct pte_call *c = (void *)ri->data;
	void *bo = (void *)regs_get_kernel_argument(regs, 2);

	c->flags = (u64 *)regs_get_kernel_argument(regs, 4);
	return (bo && c->flags && nv_import(bo)) ? 0 : 1; /* non-zero: no return handler */
}

static int nv_pte_ret(struct kretprobe_instance *ri, struct pt_regs *regs)
{
	struct pte_call *c = (void *)ri->data;

	*c->flags = (*c->flags & ~PTE_MTYPE_NV10_MASK) | (MTYPE_UC << PTE_MTYPE_NV10_SHIFT);
	if (atomic_inc_return(&uncached) <= 4)
		pr_info("amdgpu_nv_peer: an import of NVIDIA VRAM mapped uncached (MTYPE UC)\n");
	return 0;
}

static int nv_pte_ret12(struct kretprobe_instance *ri, struct pt_regs *regs)
{
	struct pte_call *c = (void *)ri->data;

	*c->flags = (*c->flags & ~PTE_MTYPE_GFX12_MASK) | (MTYPE_UC << PTE_MTYPE_GFX12_SHIFT);
	if (atomic_inc_return(&uncached) <= 4)
		pr_info("amdgpu_nv_peer: an import of NVIDIA VRAM mapped uncached (GFX12 MTYPE UC)\n");
	return 0;
}

static struct kretprobe nv_pte_krp[] = {
	{ .kp.symbol_name = "gmc_v10_0_get_vm_pte", .entry_handler = nv_pte_entry, .handler = nv_pte_ret,
	  .data_size = sizeof(struct pte_call), .maxactive = 64 },
	{ .kp.symbol_name = "gmc_v11_0_get_vm_pte", .entry_handler = nv_pte_entry, .handler = nv_pte_ret,
	  .data_size = sizeof(struct pte_call), .maxactive = 64 },
	{ .kp.symbol_name = "gmc_v12_0_get_vm_pte", .entry_handler = nv_pte_entry, .handler = nv_pte_ret12,
	  .data_size = sizeof(struct pte_call), .maxactive = 64 },
};
/* gen-offsets.sh per function: 1 its arguments are the ones read above, 0 not in this kernel, -1 other arguments */
static const int nv_pte_args[ARRAY_SIZE(nv_pte_krp)] = { AMDGPU_PTE_HOOK_V10, AMDGPU_PTE_HOOK_V11, AMDGPU_PTE_HOOK_V12 };
static bool nv_pte_on[ARRAY_SIZE(nv_pte_krp)];
static int uncached_hooks;
module_param(uncached_hooks, int, 0444);
MODULE_PARM_DESC(uncached_hooks, "read-only: the generations whose imports of NVIDIA VRAM are mapped uncached (1 GFX10, 2 GFX11, 4 GFX12)");
#if AMDGPU_BO_TBO_OFFSET < 0
#define NV_PTE_HOOK 0 /* built without the running kernel's BTF: amdgpu_bo's layout is unknown */
#else
#define NV_PTE_HOOK 1
#endif

static int __init amdgpu_nv_peer_init(void)
{
	int ret = register_kprobe(&amdgpu_nv_peer_kp);

	if (ret) {
		pr_err("amdgpu_nv_peer: cannot probe amdgpu_dma_buf_attach (is amdgpu loaded?): %d\n", ret);
		return ret;
	}
	pr_info("amdgpu_nv_peer: NVIDIA importers of amdgpu dma-bufs get VRAM (peer2peer) where amdgpu allows P2P\n");
	if (!NV_PTE_HOOK)
		pr_warn("amdgpu_nv_peer: built without BTF (pahole): on an RX 6000/7000/9000 card, its writes into NVIDIA VRAM can arrive out of order; install pahole (dwarves) and rebuild\n");
	uncached_hooks = 0;
	for (size_t i = 0; NV_PTE_HOOK && i < ARRAY_SIZE(nv_pte_krp); i++) {
		if (nv_pte_args[i] < 0)
			pr_warn("amdgpu_nv_peer: %s takes other arguments on this kernel (the build said which): no uncached mapping through it\n",
				nv_pte_krp[i].kp.symbol_name);
		nv_pte_on[i] = nv_pte_args[i] > 0 && register_kretprobe(&nv_pte_krp[i]) == 0;
		if (nv_pte_on[i]) {
			uncached_hooks |= 1 << i;
			pr_info("amdgpu_nv_peer: imports of NVIDIA VRAM mapped uncached (%s)\n", nv_pte_krp[i].kp.symbol_name);
		}
	}
	return 0;
}

static void __exit amdgpu_nv_peer_exit(void)
{
	for (size_t i = 0; i < ARRAY_SIZE(nv_pte_krp); i++)
		if (nv_pte_on[i])
			unregister_kretprobe(&nv_pte_krp[i]);
	unregister_kprobe(&amdgpu_nv_peer_kp);
	pr_info("amdgpu_nv_peer: unloaded after marking %d attachments and %d uncached PTE updates\n",
		atomic_read(&marked), atomic_read(&uncached));
}

module_init(amdgpu_nv_peer_init);
module_exit(amdgpu_nv_peer_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("VRAMShare: amdgpu dma-bufs keep VRAM for NVIDIA (static) importers");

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
 * Build: make (in this folder)     Load: sudo insmod amdgpu_nv_peer.ko     Unload: sudo rmmod amdgpu_nv_peer
 */
#include <linux/atomic.h>
#include <linux/dma-buf.h>
#include <linux/kprobes.h>
#include <linux/module.h>
#include <linux/pci.h>

static atomic_t marked = ATOMIC_INIT(0);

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

static int __init amdgpu_nv_peer_init(void)
{
	int ret = register_kprobe(&amdgpu_nv_peer_kp);

	if (ret) {
		pr_err("amdgpu_nv_peer: cannot probe amdgpu_dma_buf_attach (is amdgpu loaded?): %d\n", ret);
		return ret;
	}
	pr_info("amdgpu_nv_peer: NVIDIA importers of amdgpu dma-bufs get VRAM (peer2peer) where amdgpu allows P2P\n");
	return 0;
}

static void __exit amdgpu_nv_peer_exit(void)
{
	unregister_kprobe(&amdgpu_nv_peer_kp);
	pr_info("amdgpu_nv_peer: unloaded after marking %d attachments\n", atomic_read(&marked));
}

module_init(amdgpu_nv_peer_init);
module_exit(amdgpu_nv_peer_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("VRAMShare: amdgpu dma-bufs keep VRAM for NVIDIA (static) importers");

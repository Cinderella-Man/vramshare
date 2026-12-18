// SPDX-License-Identifier: GPL-2.0
/*
 * xe_nv_peer: Intel's xe driver hands its VRAM to NVIDIA GPUs that import its dma-bufs (VRAMShare; the Intel
 * counterpart of tools/amd/amdgpu_nv_peer, docs/arc.md).
 *
 * xe gives a dma-buf importer the buffer's VRAM (page-less BAR addresses from xe_ttm_vram_mgr_alloc_sgt) only when the
 * attachment says peer2peer. Only a dynamic importer can say so (dma_buf_dynamic_attach() with allow_peer2peer, a
 * GPL-only API). NVIDIA's nvidia-drm attaches the static way (drm_gem_prime_import), so xe_dma_buf_attach() refuses a
 * buffer that may live only in VRAM (-EOPNOTSUPP: every device-local allocation of Mesa's ANV and of Level Zero) and
 * moves any other to system memory. nvidia-drm and nvidia.ko use only the DMA addresses of what they import, so they
 * can take VRAM as it is.
 *
 * This module marks static attachments from NVIDIA PCI devices as peer2peer just before xe's attach callback runs.
 * xe's own checks in that callback still apply and clear the flag where P2P is not possible (pci_p2pdma_distance()
 * between the two devices: on desktop CPUs only AMD Zen passes). With peer2peer set, xe pins the buffer in VRAM when
 * the importer maps it and hands out BAR addresses, if the whole buffer is CPU-visible (Resizable BAR on). Nothing on
 * the NVIDIA side changes, and no GPL-only function is used outside GPL code.
 *
 * It does what a one-line change in xe_dma_buf_attach() behind a module option would do, without rebuilding xe: a
 * kprobe on xe_dma_buf_attach() (static, but its address is taken for xe_dmabuf_ops, so it is never inlined). xe must
 * be loaded first.
 *
 * Tested: an Arc B580 (Battlemage, xe, Resizable BAR on) beside a Tesla P100 on an AMD Ryzen 5 5500, kernel 7.0: with
 * the module the P100 imports the B580's VRAM through Vulkan and through VRAMShare's CUDA route and reads and writes
 * it (every word checked); without it NVIDIA's import is refused.
 *
 * Build: make (in this folder)     Load: sudo insmod xe_nv_peer.ko     Unload: sudo rmmod xe_nv_peer
 */
#include <linux/atomic.h>
#include <linux/dma-buf.h>
#include <linux/kprobes.h>
#include <linux/module.h>
#include <linux/pci.h>

static atomic_t marked = ATOMIC_INIT(0);

static int xe_nv_peer_pre(struct kprobe *p, struct pt_regs *regs)
{
	/* xe_dma_buf_attach(struct dma_buf *dmabuf, struct dma_buf_attachment *attach) */
	struct dma_buf_attachment *attach = (void *)regs_get_kernel_argument(regs, 1);
	struct pci_dev *pdev;

	if (!attach || !attach->dev || attach->importer_ops || !dev_is_pci(attach->dev))
		return 0; /* dynamic importers declare peer2peer themselves */
	pdev = to_pci_dev(attach->dev);
	if (pdev->vendor != PCI_VENDOR_ID_NVIDIA)
		return 0;
	attach->peer2peer = true;
	if (atomic_inc_return(&marked) <= 16)
		pr_info("xe_nv_peer: %zu-byte dma-buf: static attach from NVIDIA %s marked peer2peer\n",
			attach->dmabuf ? attach->dmabuf->size : 0, pci_name(pdev));
	return 0;
}

static struct kprobe xe_nv_peer_kp = {
	.symbol_name = "xe_dma_buf_attach",
	.pre_handler = xe_nv_peer_pre,
};

static int __init xe_nv_peer_init(void)
{
	int ret = register_kprobe(&xe_nv_peer_kp);

	if (ret) {
		pr_err("xe_nv_peer: cannot probe xe_dma_buf_attach (is xe loaded?): %d\n", ret);
		return ret;
	}
	pr_info("xe_nv_peer: NVIDIA importers of xe dma-bufs get VRAM (peer2peer) where xe allows P2P\n");
	return 0;
}

static void __exit xe_nv_peer_exit(void)
{
	unregister_kprobe(&xe_nv_peer_kp);
	pr_info("xe_nv_peer: unloaded after marking %d attachments\n", atomic_read(&marked));
}

module_init(xe_nv_peer_init);
module_exit(xe_nv_peer_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("VRAMShare: xe dma-bufs keep VRAM for NVIDIA (static) importers");

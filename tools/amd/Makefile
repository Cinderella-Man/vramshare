# amdgpu_nv_peer (docs/amd.md). Builds against the running kernel's headers; amdgpu_offsets.h from its BTF, made again
# at every build: a kernel update, or a pahole installed since the last build, would otherwise keep the old one.
ifneq ($(KERNELRELEASE),)
obj-m += amdgpu_nv_peer.o
else
KDIR := /lib/modules/$(shell uname -r)/build

all: amdgpu_offsets.h
	$(MAKE) -C $(KDIR) M=$(CURDIR) modules

# replaced only when it changed, so the same kernel doesn't rebuild the module
amdgpu_offsets.h: FORCE
	./gen-offsets.sh > $@.tmp && { cmp -s $@.tmp $@ && rm -f $@.tmp || mv $@.tmp $@; }

clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean
	rm -f amdgpu_offsets.h

FORCE:
.PHONY: all clean FORCE
endif

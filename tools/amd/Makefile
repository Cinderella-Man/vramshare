# amdgpu_nv_peer (docs/amd.md). Builds against the running kernel's headers; amdgpu_offsets.h from its BTF.
obj-m += amdgpu_nv_peer.o

all: amdgpu_offsets.h
	$(MAKE) -C /lib/modules/$(shell uname -r)/build M=$(CURDIR) modules

amdgpu_offsets.h: gen-offsets.sh
	./gen-offsets.sh > $@.tmp && mv $@.tmp $@

clean:
	$(MAKE) -C /lib/modules/$(shell uname -r)/build M=$(CURDIR) clean
	rm -f amdgpu_offsets.h

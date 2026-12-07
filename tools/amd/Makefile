# amdgpu_nv_peer (docs/amd.md). Builds against the running kernel's headers.
obj-m += amdgpu_nv_peer.o

all:
	$(MAKE) -C /lib/modules/$(shell uname -r)/build M=$(CURDIR) modules

clean:
	$(MAKE) -C /lib/modules/$(shell uname -r)/build M=$(CURDIR) clean

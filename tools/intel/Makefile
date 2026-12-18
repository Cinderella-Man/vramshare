# xe_nv_peer (docs/arc.md): the Intel counterpart of tools/amd/amdgpu_nv_peer. Builds against the running kernel's headers.
obj-m += xe_nv_peer.o

all:
	$(MAKE) -C /lib/modules/$(shell uname -r)/build M=$(CURDIR) modules

clean:
	$(MAKE) -C /lib/modules/$(shell uname -r)/build M=$(CURDIR) clean

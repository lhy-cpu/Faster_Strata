# HP GPU power mode modules

These optional Linux kernel modules use the BIOS WMI query protocol from the
[Linux HP WMI driver](https://github.com/torvalds/linux/blob/47c288728a64eb14e1a8f739bcb6309dcb0173e7/drivers/platform/x86/hp/hp-wmi.c).
They follow the driver's `hp_wmi_perform_query`, `victus_s_gpu_thermal_profile_get` and
`victus_s_gpu_thermal_profile_set` routines, with compact, module-local read and set helpers.

The module source files are licensed under [GNU GPL version 2](COPYING) as stated in their SPDX headers.
The upstream driver carries the `GPL-2.0-or-later` identifier and these copyright notices:

```text
Copyright (C) 2008 Red Hat <mjg@redhat.com>
Copyright (C) 2010, 2011 Anssi Hannula <anssi.hannula@iki.fi>

Portions based on wistron_btns.c:
Copyright (C) 2005 Miloslav Trmac <mitr@volny.cz>
Copyright (C) 2005 Bernhard Rosenkraenzer <bero@arklinux.org>
Copyright (C) 2005 Dmitry Torokhov <dtor@mail.ru>
```

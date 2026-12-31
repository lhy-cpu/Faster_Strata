// SPDX-License-Identifier: GPL-2.0
/*
 * hp_gpu_modes_set - set the GPU power modes of an HP OMEN laptop through the HP BIOS WMI interface, as OMEN Gaming Hub does on Windows
 * and as drivers/platform/x86/hp/hp-wmi.c does for the Victus S boards in their performance profile (victus_s_gpu_thermal_profile_set):
 * GET 0x21 (to keep the GPU slowdown temperature), SET 0x22 {ctgp_enable, ppab_enable, dstate, slowdown temp}, GET 0x21 again.
 *
 *   insmod hp_gpu_modes_set.ko ctgp=1 ppab=1 dstate=1    (the Windows performance mode: 115 W base + 35 W cTGP + 25 W Dynamic Boost)
 *   insmod hp_gpu_modes_set.ko ctgp=0 ppab=1 dstate=1    (what this laptop reports under Linux by default: 140 W)
 * The module does its work at load; remove it right after (rmmod).
 */
#include <linux/acpi.h>
#include <linux/module.h>
#include <linux/slab.h>
#include <linux/wmi.h>

#define HPWMI_BIOS_GUID "5FB7F034-2C63-45E9-BE91-3D44E2C707E4"
#define HPWMI_GM 0x20008

static int ctgp = 1, ppab = 1, dstate = 1;
module_param(ctgp, int, 0444);
module_param(ppab, int, 0444);
module_param(dstate, int, 0444);

struct bios_args { u32 signature, command, commandtype, datasize; u8 data[128]; };
struct bios_return { u32 sigpass, return_code; };

static int query(u32 commandtype, u8 *buf, int insize, int outsize)
{
	struct acpi_buffer input, output = { ACPI_ALLOCATE_BUFFER, NULL };
	struct bios_args *args;
	union acpi_object *obj;
	int mid = outsize > 128 ? 4 : outsize > 4 ? 3 : outsize > 0 ? 2 : 1;   /* encode_outsize_for_pvsz */
	int ret, n;

	args = kzalloc(sizeof(*args), GFP_KERNEL);
	if (!args)
		return -ENOMEM;
	args->signature = 0x55434553;
	args->command = HPWMI_GM;
	args->commandtype = commandtype;
	args->datasize = insize;
	memcpy(args->data, buf, insize);
	input.length = sizeof(*args);
	input.pointer = args;
	ret = wmi_evaluate_method(HPWMI_BIOS_GUID, 0, mid, &input, &output) ? -EIO : 0;
	obj = output.pointer;
	if (!ret && (!obj || obj->type != ACPI_TYPE_BUFFER || obj->buffer.length < sizeof(struct bios_return)))
		ret = -EINVAL;
	if (!ret) {
		ret = ((struct bios_return *)obj->buffer.pointer)->return_code;
		n = min_t(int, outsize, obj->buffer.length - sizeof(struct bios_return));
		if (!ret && n > 0)
			memcpy(buf, obj->buffer.pointer + sizeof(struct bios_return), n);
	}
	kfree(obj);
	kfree(args);
	return ret;
}

static void show(const char *when)
{
	u8 gm[4] = { 0 };
	int r = query(0x21, gm, sizeof(gm), sizeof(gm));

	pr_info("hp_gpu_modes_set: %s: ret %d  ctgp_enable %u  ppab_enable %u  dstate %u  gpu_slowdown_temp %u\n",
		when, r, gm[0], gm[1], gm[2], gm[3]);
}

static int __init hp_gpu_modes_set_init(void)
{
	u8 gm[4] = { 0 };
	int r;

	if (!wmi_has_guid(HPWMI_BIOS_GUID) || ctgp < 0 || ctgp > 1 || ppab < 0 || ppab > 1 || dstate < 1 || dstate > 4) {
		pr_info("hp_gpu_modes_set: no HP BIOS WMI interface or a parameter out of range: nothing set\n");
		return 0;
	}
	r = query(0x21, gm, sizeof(gm), sizeof(gm));
	if (r) {
		pr_warn("hp_gpu_modes_set: GET 0x21 failed (%d): nothing set\n", r);
		return 0;
	}
	pr_info("hp_gpu_modes_set: before: ctgp_enable %u  ppab_enable %u  dstate %u  gpu_slowdown_temp %u\n", gm[0], gm[1], gm[2], gm[3]);
	gm[0] = ctgp;
	gm[1] = ppab;
	gm[2] = dstate;           /* gm[3], the slowdown temperature, stays what the firmware had */
	r = query(0x22, gm, sizeof(gm), 0);
	pr_info("hp_gpu_modes_set: SET 0x22 {ctgp %d, ppab %d, dstate %d}: ret %d\n", ctgp, ppab, dstate, r);
	show("after");
	return 0;
}

static void __exit hp_gpu_modes_set_exit(void) {}

module_init(hp_gpu_modes_set_init);
module_exit(hp_gpu_modes_set_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("HP OMEN GPU power modes (cTGP / PPAB / dstate) through the HP BIOS WMI interface");

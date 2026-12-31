// SPDX-License-Identifier: GPL-2.0
/*
 * hp_gpu_modes_read - READ-ONLY: print what the HP BIOS WMI interface reports for the GPU power modes of an OMEN laptop.
 *
 * Sends the same GET queries as drivers/platform/x86/hp/hp-wmi.c (victus_s_gpu_thermal_profile_get and the system design data
 * read), and nothing else: HPWMI_GM (0x20008) command 0x21 GET_GPU_THERMAL_MODES and 0x28 GET_SYSTEM_DESIGN_DATA.
 * No SET query is sent.  The module prints the answers at load and is meant to be removed right after (rmmod).
 */
#include <linux/acpi.h>
#include <linux/module.h>
#include <linux/slab.h>
#include <linux/wmi.h>

#define HPWMI_BIOS_GUID "5FB7F034-2C63-45E9-BE91-3D44E2C707E4"
#define HPWMI_GM 0x20008

struct bios_args { u32 signature, command, commandtype, datasize; u8 data[128]; };
struct bios_return { u32 sigpass, return_code; };

static int query(u32 commandtype, u8 *out, int outsize)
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
	args->datasize = outsize;           /* as hp-wmi: insize == outsize for these GETs, the input bytes are zero */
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
			memcpy(out, obj->buffer.pointer + sizeof(struct bios_return), n);
	}
	kfree(obj);
	kfree(args);
	return ret;
}

static int __init hp_gpu_modes_read_init(void)
{
	u8 gm[4] = { 0 }, sd[128] = { 0 };
	int r;

	if (!wmi_has_guid(HPWMI_BIOS_GUID)) {
		pr_info("hp_gpu_modes_read: no HP BIOS WMI interface\n");
		return 0;
	}
	r = query(0x21, gm, sizeof(gm));
	pr_info("hp_gpu_modes_read: GET_GPU_THERMAL_MODES (0x21): ret %d  ctgp_enable %u  ppab_enable %u  dstate %u  gpu_slowdown_temp %u\n",
		r, gm[0], gm[1], gm[2], gm[3]);
	r = query(0x28, sd, sizeof(sd));
	pr_info("hp_gpu_modes_read: GET_SYSTEM_DESIGN_DATA (0x28): ret %d  bytes %*ph\n", r, 16, sd);
	return 0;
}

static void __exit hp_gpu_modes_read_exit(void) {}

module_init(hp_gpu_modes_read_init);
module_exit(hp_gpu_modes_read_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("read-only: HP OMEN GPU power modes (cTGP / PPAB) through the HP BIOS WMI interface");

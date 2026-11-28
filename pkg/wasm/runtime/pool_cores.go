package runtime

import (
	"os"
	"runtime"
	"strconv"
	"strings"
)

// poolCPUs is the CPU count DefaultPoolSize sizes the foundation pool by: two
// per physical core this process may run on. An instance is one guest thread,
// so the pool gets one instance per physical core whether or not the cores
// have SMT siblings. On an SMT machine this is the same as NumCPU (cpus/2 =
// cores); on one without SMT (or with SMT off) every core gets an instance.
//
// Measured (perf/pipeline-bench, ModernBERT fp32, 512 tokens):
//   - 4 cores / 8 threads: pool 4 = 0.221 scores/s, 6 = 0.217, 8 = 0.243
//     (an SMT sibling adds ~0-10% for another ~1.7 GB foundation copy);
//   - 8 cores, one thread each: pool 4 = 0.217 scores/s, 8 = 0.300; replayed
//     epoch 729 s -> 461 s, scores bit-identical.
//
// Linux only (the CPU affinity in /proc/self/status and the core ids in
// sysfs); anywhere else, or if those cannot be read, it is NumCPU.
func poolCPUs() int {
	n := runtime.NumCPU()
	if c := physicalCores(); c > 0 && 2*c != n {
		return 2 * c
	}
	return n
}

// physicalCores counts the distinct (package, core) pairs among the CPUs this
// process may run on; 0 when unknown.
func physicalCores() int {
	b, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0
	}
	var list string
	for _, line := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(line, "Cpus_allowed_list:") {
			list = strings.TrimSpace(strings.TrimPrefix(line, "Cpus_allowed_list:"))
		}
	}
	cpus := parseCPUList(list)
	if len(cpus) == 0 {
		return 0
	}
	cores := map[string]bool{}
	for _, c := range cpus {
		dir := "/sys/devices/system/cpu/cpu" + strconv.Itoa(c) + "/topology/"
		pkg, err1 := os.ReadFile(dir + "physical_package_id")
		core, err2 := os.ReadFile(dir + "core_id")
		if err1 != nil || err2 != nil {
			return 0
		}
		cores[strings.TrimSpace(string(pkg))+"/"+strings.TrimSpace(string(core))] = true
	}
	return len(cores)
}

// parseCPUList parses a kernel CPU list ("0-3,8,10-11"); nil if malformed.
func parseCPUList(s string) []int {
	var out []int
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		lo, hi, isRange := strings.Cut(part, "-")
		a, err := strconv.Atoi(lo)
		if err != nil {
			return nil
		}
		z := a
		if isRange {
			if z, err = strconv.Atoi(hi); err != nil || z < a {
				return nil
			}
		}
		for i := a; i <= z; i++ {
			out = append(out, i)
		}
	}
	return out
}

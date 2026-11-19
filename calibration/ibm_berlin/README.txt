Supplemental Material: ibm_berlin calibration data for all hardware demonstrations

Calibration snapshots reported by the provider (IBM Quantum Platform, backend
properties) for the execution time of each job, restricted to the physical
qubits and CZ couplers used by that job's transpiled circuit.

ibm_berlin_jobs.csv      one row per job: demonstration, job ID, result file,
                         execution start/stop (UTC), timestamp of the
                         calibration snapshot, number of qubits and couplers
ibm_berlin_qubits.csv    per job and physical qubit: T1_us, T2_us,
                         readout_err, p_meas0_prep1 = P(0|1),
                         p_meas1_prep0 = P(1|0), sx_err, readout_len_ns
ibm_berlin_couplers.csv  per job and coupler "a-b" (physical indices):
                         gate (cz), error, length_ns

An error of exactly 1 is the provider's flag for a faulty gate.
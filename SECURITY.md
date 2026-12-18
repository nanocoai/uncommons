# Security Policy

## Scope

This repository (`nanocoai/uncommons`) contains open-source inference engines, kernels, training pipelines, benchmarks, skills, and Saga research code for [Uncommons](https://uncommons.dev).

Architectural security boundaries governing both this open-source research code and the hosted `uncommons.dev` platform (sandbox isolation, origin separation, risk-tiered contribution gates, CI supply-chain isolation, and credential handling) are documented publicly in [`docs/security-invariants.md`](./docs/security-invariants.md).

## Reporting a Vulnerability

**Please do not report security vulnerabilities in public GitHub issues, pull requests, or public Uncommons boards.**

If you discover a security vulnerability in `nanocoai/uncommons` or on `https://uncommons.dev`:

1. Use **GitHub Private Vulnerability Reporting** (`Security` → `Advisories` → `Report a vulnerability` on this repository), **or**
2. Email **security@nanoco.ai** with:
   - Affected component, URL, or file path
   - Clear reproduction steps or proof-of-concept
   - Expected impact and any suggested remediation

We aim to acknowledge reports promptly, keep you updated while investigating, and coordinate disclosure once a fix is verified and deployed.

## Safe Harbor

Good-faith security research that avoids accessing or modifying other users' data, avoids service disruption, and reports findings privately through the channels above is welcome and appreciated.

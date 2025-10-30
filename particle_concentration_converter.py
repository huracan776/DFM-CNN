#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Particle Count to Mass/Particle Concentration Converter

Convert experimental particle counts to mass concentration based on given
log-linear relationships, and convert mass concentration to particle
concentration using spherical particle mass.
"""

import math


class ParticleConcentrationConverter:
    """
    Converter between particle count, mass concentration (ng/mL), and
    particle concentration (particles/mL).

    Supported PSNP sizes for log-linear fit:
    - 200 nm: log(y) = 0.9833 * log(x) + 0.7723
    - 300 nm: log(y) = 0.9989 * log(x) + 0.4622
    - 400 nm: log(y) = 0.9993 * log(x) + 0.2414

    Where:
    y = particle count observed experimentally
    x = mass concentration (ng/mL)
    """

    def __init__(self):
        # Define log-linear parameters for different PSNP sizes
        self.coefficients = {
            200: {'slope': 0.9833, 'intercept': 0.7723},
            300: {'slope': 0.9989, 'intercept': 0.4622},
            400: {'slope': 0.9993, 'intercept': 0.2414}
        }

    def particle_count_to_concentration(self, particle_count, particle_size_nm):
        """
        Convert particle count to mass concentration.

        Parameters:
        - particle_count (float): observed particle count (y)
        - particle_size_nm (int): particle size in nm (200, 300, 400 supported)

        Returns:
        - float: mass concentration (ng/mL)

        Derivation:
        log(y) = slope * log(x) + intercept
        log(x) = (log(y) - intercept) / slope
        x = 10 ** ((log(y) - intercept) / slope)
        """
        if particle_size_nm not in self.coefficients:
            raise ValueError(
                f"Unsupported particle size: {particle_size_nm} nm. Supported: {list(self.coefficients.keys())}"
            )

        if particle_count <= 0:
            raise ValueError("Particle count must be greater than 0")

        # Get coefficients for the specified size
        coeff = self.coefficients[particle_size_nm]
        slope = coeff['slope']
        intercept = coeff['intercept']

        # Compute mass concentration
        log_y = math.log10(particle_count)
        log_x = (log_y - intercept) / slope
        concentration = 10 ** log_x

        return concentration

    def concentration_to_particle_count(self, concentration, particle_size_nm):
        """
        Convert mass concentration to particle count (for verification).

        Parameters:
        - concentration (float): mass concentration (ng/mL)
        - particle_size_nm (int): particle size in nm (200, 300, 400 supported)

        Returns:
        - float: expected particle count
        """
        if particle_size_nm not in self.coefficients:
            raise ValueError(
                f"Unsupported particle size: {particle_size_nm} nm. Supported: {list(self.coefficients.keys())}"
            )

        if concentration <= 0:
            raise ValueError("Mass concentration must be greater than 0")

        # Get coefficients for the specified size
        coeff = self.coefficients[particle_size_nm]
        slope = coeff['slope']
        intercept = coeff['intercept']

        # Compute particle count
        log_x = math.log10(concentration)
        log_y = slope * log_x + intercept
        particle_count = 10 ** log_y

        return particle_count

    def batch_convert(self, particle_counts, particle_size_nm):
        """
        Batch convert particle counts to mass concentrations.

        Parameters:
        - particle_counts (list): list of particle counts
        - particle_size_nm (int): particle size in nm

        Returns:
        - list: list of mass concentrations
        """
        concentrations = []
        for count in particle_counts:
            try:
                conc = self.particle_count_to_concentration(count, particle_size_nm)
                concentrations.append(conc)
            except ValueError as e:
                print(f"Warning: failed to convert count {count}: {e}")
                concentrations.append(None)

        return concentrations

    def mass_concentration_to_particle_concentration(self, mass_concentration_mg_ml, radius_nm, density_g_cm3=1.05):
        """
        Convert mass concentration to particle concentration (particles/mL).

        Using: m_total = (4/3) * π * r^3 * ρ * n
        Solve for n: n = m_total / ((4/3) * π * r^3 * ρ)

        Parameters:
        - mass_concentration_mg_ml (float): mass concentration (mg/mL)
        - radius_nm (float): particle radius (nm)
        - density_g_cm3 (float): particle density (g/cm³), default 1.05 (PSNP)

        Returns:
        - float: particle concentration (particles/mL)
        """
        if mass_concentration_mg_ml <= 0:
            raise ValueError("Mass concentration must be greater than 0")
        if radius_nm <= 0:
            raise ValueError("Particle radius must be greater than 0")
        if density_g_cm3 <= 0:
            raise ValueError("Density must be greater than 0")

        # Unit conversions
        mass_conc_g_ml = mass_concentration_mg_ml * 1e-3  # mg/mL -> g/mL
        radius_cm = radius_nm * 1e-7                      # nm -> cm

        # Mass of a single spherical particle (g)
        volume_single_particle = (4/3) * math.pi * (radius_cm ** 3)  # cm³
        mass_single_particle = volume_single_particle * density_g_cm3  # g

        # Particle concentration (particles/mL)
        particle_concentration = mass_conc_g_ml / mass_single_particle

        return particle_concentration

    def particle_concentration_to_mass_concentration(self, particle_concentration_per_ml, radius_nm, density_g_cm3=1.05):
        """
        Convert particle concentration to mass concentration (for verification).

        Using: m_total = (4/3) * π * r^3 * ρ * n

        Parameters:
        - particle_concentration_per_ml (float): particle concentration (particles/mL)
        - radius_nm (float): particle radius (nm)
        - density_g_cm3 (float): particle density (g/cm³)

        Returns:
        - float: mass concentration (mg/mL)
        """
        if particle_concentration_per_ml <= 0:
            raise ValueError("Particle concentration must be greater than 0")
        if radius_nm <= 0:
            raise ValueError("Particle radius must be greater than 0")
        if density_g_cm3 <= 0:
            raise ValueError("Density must be greater than 0")

        # Unit conversions
        radius_cm = radius_nm * 1e-7

        # Mass of a single particle (g)
        volume_single_particle = (4/3) * math.pi * (radius_cm ** 3)  # cm³
        mass_single_particle = volume_single_particle * density_g_cm3  # g

        # Total mass concentration (g/mL)
        mass_conc_g_ml = particle_concentration_per_ml * mass_single_particle

        # Convert to mg/mL
        mass_conc_mg_ml = mass_conc_g_ml * 1e3

        return mass_conc_mg_ml

    def print_mass_to_particle_conversion_info(self, mass_concentration_mg_ml, radius_nm, density_g_cm3=1.05):
        """
        Print information for mass concentration to particle concentration conversion.
        """
        try:
            particle_conc = self.mass_concentration_to_particle_concentration(
                mass_concentration_mg_ml, radius_nm, density_g_cm3
            )

            print(f"\n=== Mass → Particle Concentration Conversion ===")
            print(f"Particle radius: {radius_nm} nm")
            print(f"Particle density: {density_g_cm3} g/cm³")
            print(f"Mass concentration: {mass_concentration_mg_ml} mg/mL")
            print(f"Particle concentration: {particle_conc:.2e} particles/mL")
            print(f"Particle concentration: {particle_conc:,.0f} particles/mL")

            # Verify conversion
            verify_mass = self.particle_concentration_to_mass_concentration(
                particle_conc, radius_nm, density_g_cm3
            )
            print(f"Verified mass concentration: {verify_mass:.6f} mg/mL")
            print(f"Absolute error: {abs(mass_concentration_mg_ml - verify_mass):.2e} mg/mL")

            return particle_conc

        except ValueError as e:
            print(f"Conversion error: {e}")
            return None

    def print_conversion_info(self, particle_count, particle_size_nm):
        """
        Print information for particle count to mass concentration conversion.
        """
        try:
            concentration = self.particle_count_to_concentration(particle_count, particle_size_nm)

            print(f"\n=== Particle Count → Mass Concentration Conversion ===")
            print(f"Particle size: {particle_size_nm} nm")
            print(f"Particle count: {particle_count:,.0f}")
            print(f"Mass concentration: {concentration:.4f} ng/mL")

            # Verify conversion
            verify_count = self.concentration_to_particle_count(concentration, particle_size_nm)
            print(f"Verified particle count: {verify_count:.0f}")
            print(f"Absolute error: {abs(particle_count - verify_count):.2f}")

            return concentration

        except ValueError as e:
            print(f"Conversion error: {e}")
            return None


def main():
    """
    Main function - usage demonstration.
    """
    converter = ParticleConcentrationConverter()

    print("=== PSNP Concentration Converter ===")
    print("Feature 1: Particle count → Mass concentration (supports 200 nm, 300 nm, 400 nm)")
    print("Feature 2: Mass concentration → Particle concentration (supports any size)")
    print()

    # Feature 1: mass concentration when particle count is 27918 for 200 nm PSNP
    print("=== Feature 1: Particle count → Mass concentration ===")
    print("Example calculation:")
    converter.print_conversion_info(27918, 200)

    print("\n" + "=" * 60)
    print("More examples:")

    test_cases = [
        (10000, 200),
        (50000, 300),
        (100000, 400)
    ]

    for count, size in test_cases:
        converter.print_conversion_info(count, size)

    print("\n" + "=" * 60)
    print("=== Feature 2: Mass concentration → Particle concentration ===")

    # Example: particle concentration in a 50 mg/mL solution with 150 nm radius
    print("Example: Particle concentration in 50 mg/mL solution, radius 150 nm")
    converter.print_mass_to_particle_conversion_info(50, 150, 1.05)

    print("\nMore examples:")
    mass_test_cases = [
        (1, 50, 1.05),    # 1 mg/mL, radius 50 nm
        (10, 75, 1.05),   # 10 mg/mL, radius 75 nm
        (50, 100, 1.05),  # 50 mg/mL, radius 100 nm
    ]

    for mass, radius, density in mass_test_cases:
        converter.print_mass_to_particle_conversion_info(mass, radius, density)


if __name__ == "__main__":
    main()
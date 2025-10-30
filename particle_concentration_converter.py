#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
颗粒数到质量浓度换算脚本
Particle Count to Mass Concentration Converter

根据给定的线性关系，将实验得到的样品颗粒数换算为样品的质量浓度
"""

import math


class ParticleConcentrationConverter:
    """
    颗粒数到质量浓度的换算器
    
    支持的PSNP尺寸：
    - 200nm: log(y) = 0.9833*log(x) + 0.7723
    - 300nm: log(y) = 0.9989*log(x) + 0.4622  
    - 400nm: log(y) = 0.9993*log(x) + 0.2414
    
    其中：
    y = 实验得到的样品颗粒数
    x = 样品的质量浓度 (ng/mL)
    """
    
    def __init__(self):
        # 定义不同尺寸PSNP的线性关系参数
        self.coefficients = {
            200: {'slope': 0.9833, 'intercept': 0.7723},
            300: {'slope': 0.9989, 'intercept': 0.4622},
            400: {'slope': 0.9993, 'intercept': 0.2414}
        }
    
    def particle_count_to_concentration(self, particle_count, particle_size_nm):
        """
        将颗粒数转换为质量浓度
        
        参数:
        particle_count (float): 实验得到的颗粒数 (y)
        particle_size_nm (int): 颗粒尺寸，支持200, 300, 400 nm
        
        返回:
        float: 质量浓度 (ng/mL)
        
        公式推导:
        log(y) = slope * log(x) + intercept
        log(x) = (log(y) - intercept) / slope
        x = 10^((log(y) - intercept) / slope)
        """
        if particle_size_nm not in self.coefficients:
            raise ValueError(f"不支持的颗粒尺寸: {particle_size_nm}nm。支持的尺寸: {list(self.coefficients.keys())}")
        
        if particle_count <= 0:
            raise ValueError("颗粒数必须大于0")
        
        # 获取对应尺寸的系数
        coeff = self.coefficients[particle_size_nm]
        slope = coeff['slope']
        intercept = coeff['intercept']
        
        # 计算质量浓度
        # log(y) = slope * log(x) + intercept
        # log(x) = (log(y) - intercept) / slope
        log_y = math.log10(particle_count)
        log_x = (log_y - intercept) / slope
        concentration = 10 ** log_x
        
        return concentration
    
    def concentration_to_particle_count(self, concentration, particle_size_nm):
        """
        将质量浓度转换为颗粒数（验证用）
        
        参数:
        concentration (float): 质量浓度 (ng/mL)
        particle_size_nm (int): 颗粒尺寸，支持200, 300, 400 nm
        
        返回:
        float: 预期的颗粒数
        """
        if particle_size_nm not in self.coefficients:
            raise ValueError(f"不支持的颗粒尺寸: {particle_size_nm}nm。支持的尺寸: {list(self.coefficients.keys())}")
        
        if concentration <= 0:
            raise ValueError("质量浓度必须大于0")
        
        # 获取对应尺寸的系数
        coeff = self.coefficients[particle_size_nm]
        slope = coeff['slope']
        intercept = coeff['intercept']
        
        # 计算颗粒数
        # log(y) = slope * log(x) + intercept
        log_x = math.log10(concentration)
        log_y = slope * log_x + intercept
        particle_count = 10 ** log_y
        
        return particle_count
    
    def batch_convert(self, particle_counts, particle_size_nm):
        """
        批量转换颗粒数到质量浓度
        
        参数:
        particle_counts (list): 颗粒数列表
        particle_size_nm (int): 颗粒尺寸
        
        返回:
        list: 质量浓度列表
        """
        concentrations = []
        for count in particle_counts:
            try:
                conc = self.particle_count_to_concentration(count, particle_size_nm)
                concentrations.append(conc)
            except ValueError as e:
                print(f"警告: 颗粒数 {count} 转换失败: {e}")
                concentrations.append(None)
        
        return concentrations
    
    def mass_concentration_to_particle_concentration(self, mass_concentration_mg_ml, radius_nm, density_g_cm3=1.05):
        """
        将质量浓度转换为颗粒浓度 (particles/mL)
        
        使用公式: m = (4/3)πr³ρn
        求解 n = m / ((4/3)πr³ρ)
        
        参数:
        mass_concentration_mg_ml (float): 质量浓度 (mg/mL)
        radius_nm (float): 颗粒半径 (nm)
        density_g_cm3 (float): 颗粒密度 (g/cm³)，默认为1.05 (PSNP的密度)
        
        返回:
        float: 颗粒浓度 (particles/mL)
        """
        if mass_concentration_mg_ml <= 0:
            raise ValueError("质量浓度必须大于0")
        if radius_nm <= 0:
            raise ValueError("颗粒半径必须大于0")
        if density_g_cm3 <= 0:
            raise ValueError("密度必须大于0")
        
        # 单位转换
        # 质量浓度: mg/mL -> g/mL
        mass_conc_g_ml = mass_concentration_mg_ml * 1e-3
        
        # 半径: nm -> cm
        radius_cm = radius_nm * 1e-7
        
        # 计算单个颗粒的质量 (g)
        # m_single = (4/3)πr³ρ
        volume_single_particle = (4/3) * math.pi * (radius_cm ** 3)  # cm³
        mass_single_particle = volume_single_particle * density_g_cm3  # g
        
        # 计算颗粒浓度 (particles/mL)
        # n = m_total / m_single
        particle_concentration = mass_conc_g_ml / mass_single_particle
        
        return particle_concentration
    
    def particle_concentration_to_mass_concentration(self, particle_concentration_per_ml, radius_nm, density_g_cm3=1.05):
        """
        将颗粒浓度转换为质量浓度 (验证用)
        
        使用公式: m = (4/3)πr³ρn
        
        参数:
        particle_concentration_per_ml (float): 颗粒浓度 (particles/mL)
        radius_nm (float): 颗粒半径 (nm)
        density_g_cm3 (float): 颗粒密度 (g/cm³)
        
        返回:
        float: 质量浓度 (mg/mL)
        """
        if particle_concentration_per_ml <= 0:
            raise ValueError("颗粒浓度必须大于0")
        if radius_nm <= 0:
            raise ValueError("颗粒半径必须大于0")
        if density_g_cm3 <= 0:
            raise ValueError("密度必须大于0")
        
        # 半径: nm -> cm
        radius_cm = radius_nm * 1e-7
        
        # 计算单个颗粒的质量 (g)
        volume_single_particle = (4/3) * math.pi * (radius_cm ** 3)  # cm³
        mass_single_particle = volume_single_particle * density_g_cm3  # g
        
        # 计算总质量浓度 (g/mL)
        mass_conc_g_ml = particle_concentration_per_ml * mass_single_particle
        
        # 转换为 mg/mL
        mass_conc_mg_ml = mass_conc_g_ml * 1e3
        
        return mass_conc_mg_ml
    
    def print_mass_to_particle_conversion_info(self, mass_concentration_mg_ml, radius_nm, density_g_cm3=1.05):
        """
        打印质量浓度到颗粒浓度的转换信息
        """
        try:
            particle_conc = self.mass_concentration_to_particle_concentration(
                mass_concentration_mg_ml, radius_nm, density_g_cm3
            )
            
            print(f"\n=== 质量浓度到颗粒浓度转换 ===")
            print(f"颗粒半径: {radius_nm} nm")
            print(f"颗粒密度: {density_g_cm3} g/cm³")
            print(f"质量浓度: {mass_concentration_mg_ml} mg/mL")
            print(f"颗粒浓度: {particle_conc:.2e} particles/mL")
            print(f"颗粒浓度: {particle_conc:,.0f} particles/mL")
            
            # 验证转换
            verify_mass = self.particle_concentration_to_mass_concentration(
                particle_conc, radius_nm, density_g_cm3
            )
            print(f"验证质量浓度: {verify_mass:.6f} mg/mL")
            print(f"误差: {abs(mass_concentration_mg_ml - verify_mass):.2e} mg/mL")
            
            return particle_conc
            
        except ValueError as e:
            print(f"转换错误: {e}")
            return None
    
    def print_conversion_info(self, particle_count, particle_size_nm):
        """
        打印转换信息
        """
        try:
            concentration = self.particle_count_to_concentration(particle_count, particle_size_nm)
            
            print(f"\n=== 颗粒数到质量浓度转换 ===")
            print(f"颗粒尺寸: {particle_size_nm} nm")
            print(f"颗粒数: {particle_count:,.0f}")
            print(f"质量浓度: {concentration:.4f} ng/mL")
            
            # 验证转换
            verify_count = self.concentration_to_particle_count(concentration, particle_size_nm)
            print(f"验证颗粒数: {verify_count:.0f}")
            print(f"误差: {abs(particle_count - verify_count):.2f}")
            
            return concentration
            
        except ValueError as e:
            print(f"转换错误: {e}")
            return None


def main():
    """
    主函数 - 演示脚本使用
    """
    converter = ParticleConcentrationConverter()
    
    print("=== PSNP颗粒浓度换算器 ===")
    print("功能1: 颗粒数到质量浓度换算 (支持200nm, 300nm, 400nm)")
    print("功能2: 质量浓度到颗粒浓度换算 (支持任意尺寸)")
    print()
    
    # 功能1: 计算200nm PSNP颗粒数为27918时的质量浓度
    print("=== 功能1: 颗粒数到质量浓度换算 ===")
    print("计算示例:")
    result = converter.print_conversion_info(27918, 200)
    
    print("\n" + "="*60)
    print("其他示例:")
    
    # 其他示例
    test_cases = [
        (10000, 200),
        (50000, 300), 
        (100000, 400)
    ]
    
    for count, size in test_cases:
        converter.print_conversion_info(count, size)
    
    print("\n" + "="*60)
    print("=== 功能2: 质量浓度到颗粒浓度换算 ===")
    
    # 你提供的示例：50mg/ml溶液中半径100nm的PSNP颗粒数
    print("示例计算：50mg/mL溶液中半径100nm的PSNP颗粒浓度")
    converter.print_mass_to_particle_conversion_info(50, 150, 1.05)
    
    print("\n其他示例:")
    # 其他质量浓度到颗粒浓度的示例
    mass_test_cases = [
        (1, 50, 1.05),    # 1mg/mL, 半径50nm
        (10, 75, 1.05),   # 10mg/mL, 半径75nm
        (50, 100, 1.05), # 100mg/mL, 半径150nm
    ]
    
    for mass, radius, density in mass_test_cases:
        converter.print_mass_to_particle_conversion_info(mass, radius, density)


if __name__ == "__main__":
    main()
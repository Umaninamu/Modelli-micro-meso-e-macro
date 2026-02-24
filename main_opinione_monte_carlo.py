# -*- coding: utf-8 -*-
import numpy as np
import mesoscopici as mes
# x = mes.mean_field(100, 5, np.random.uniform(0, 1, 10000), 10, 0.1, 0.15, 2)
# presa degli input
dim = int(input('Scegli la dimensione del problema: '))
# interazione = int(input('Scegli l\'interazione: \n1) Simmetrica \n2) Non Simmetrica \n'))
interazione = 1
try: N = int(input("Scegli il numero di agenti (consigliato: 10000): "))
except: N = 10000
try: M = int(input("Scegli il numero di agenti con cui mediare (consigliato: 10): "))
except: M = 10
x0 = np.random.uniform(0, 1, [N, dim]) #distribuzione iniziale uniforme

# f = int(input('''Scegli la distribuzione iniziale: \n1) Uniforme (Simmetrica) \n2) Normale (Simmetrica) 
# 3) Esponenziale (Non simmetrica, Normalizzata) \n4) Weibull (Non simmetrica, Normalizzata) \n'''))
# if f == 1: #Uniforme
#     x0 = np.random.uniform(0.0, 1.0, N)
# elif f == 2: #Normale
#     x0 = np.random.normal(0.5, pow(0.3, 4), N)
# elif f == 3:
#     x0 = np.random.exponential(1, N)
#     x0 = x0 / np.max(x0) #non sono compese tra 0 e 1, quindi normalizzo
# elif f == 4:
#     x0 = np.random.weibull(1.5, N)
#     x0 = x0 / np.max(x0) #non sono compese tra 0 e 1, quindi normalizzo
# else:
#    raise ValueError("distribution not found!")


try: T = float(input('Scegli il tempo finale (consigliato: 10): '))
except: T = 10
try: dt = float(input('Scegli il passo temporale (consigliato 200 iterazioni): '))
except: dt = T / 200
try: eps = float(input('Scegli il parametro di confidenza (consigliato: 0.15 o 0.5): '))
except: eps = 0.15
# leader = input('Scegli se avere un leader (si == 1): ')
# if leader in ['si', '1']:
#     #IL LEADER è SEMPRE L'OPINIONE 0
#     leader = True
#     x0[0] = float(input('Scegli quale opinione tra 0 e 1 per il leader: '))
# else:
#     leader = False

x = mes.mean_field(N, M, x0, T, dt, interazione, eps, dim)
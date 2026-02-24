# -*- coding: utf-8 -*-
import numpy as np
from matplotlib import pyplot as plt
import opinione_traffico_folla as otf


'''Modello delle opinioni + Leader + Stormo (a parte)'''

# presa degli input
try: N = int(input("Scegli il numero di agenti (consigliato: 100): "))
except: N = 100
f = int(input('''Scegli la distribuzione iniziale: \n1) Uniforme (Simmetrica) \n2) Normale (Simmetrica) 
3) Esponenziale (Non simmetrica, Normalizzata) \n4) Weibull (Non simmetrica, Normalizzata) \n'''))
if f == 1: #Uniforme
    x0 = np.random.uniform(0.0, 1.0, N)
elif f == 2: #Normale
    x0 = np.random.normal(0.5, pow(0.3, 4), N)
elif f == 3:
    x0 = np.random.exponential(1, N)
    x0 = x0 / np.max(x0) #non sono compese tra 0 e 1, quindi normalizzo
elif f == 4:
    x0 = np.random.weibull(1.5, N)
    x0 = x0 / np.max(x0) #non sono compese tra 0 e 1, quindi normalizzo
else:
   raise ValueError("distribution not found!")

interazione = int(input('Scegli l\'interazione: \n1) Simmetrica \n2) Non Simmetrica \n'))
T = float(input('Scegli il tempo finale: '))
dt = float(input('Scegli il passo temporale (consigliato non piu di 1000 iterazioni): '))
eps = float(input('Scegli il parametro di confidenza: '))
leader = input('Scegli se avere un leader (si == 1): ')
if leader in ['si', '1']:
    #IL LEADER è SEMPRE L'OPINIONE 0
    leader = True
    x0[0] = float(input('Scegli quale opinione tra 0 e 1 per il leader: '))
else:
    leader = False
    

## punto 1
t, X, A = otf.opinion_HegselmannKrause_numsol(N, x0, T, dt, interazione, eps, leader)

plt.figure(0) #apre la figura vuota
plt.plot(t, X, linewidth = 0.8) #fa il grafico
plt.xlim([0, T])
plt.ylim([-0.1, 1.1])
plt.xlabel('tempo')
plt.ylabel('opinioni')
plt.title('soluzione numerica')
# plt.savefig('immagini_video\meso\mco\mco.9.6.0.png')

## punto 2
Mean = np.mean(X[:][:], axis=1)
Var = np.var(X[:][:], axis=1)
if interazione == 2: #solo interazioni non simmetriche
    eigMul = np.array([np.count_nonzero(abs(np.linalg.eigvals(A[i].T) - 1) <= 0.01) for i in range(np.size(A, 0))])
    print('Il numero di clusters al tempo finale è: ', eigMul[-1])
plt.figure(1)
plt.subplot(3, 1, 1)
plt.plot(t, Mean, linewidth=1)
plt.xlim([0, T])
plt.ylim([0, 1])
plt.xlabel('tempo')
plt.ylabel('media')
plt.subplot(3, 1, 2)
plt.plot(t, Var, linewidth=1)
plt.yscale('log')
plt.xlim([0, T])
plt.xlabel('tempo')
plt.ylabel('Var')
if interazione == 2: #solo interazioni non simmetriche
    plt.subplot(3, 1, 3)
    plt.plot(t, eigMul, linewidth = 1)
    plt.xlim([0, T])
    # plt.ylim([0, min(N, int(1 / eps))])
    plt.ylim([0, max(eigMul) + 1])
    plt.xlabel('tempo')
    plt.ylabel('eigMul 1')
# plt.savefig('immagini_video\meso\mco\mco.9.6.1.png')

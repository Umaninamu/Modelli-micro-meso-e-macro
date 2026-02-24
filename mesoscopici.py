# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import norm
import random as rnd

'''Il tasso di convergenza si calcola in scala logaritmica con N sulle X e errore sulle Y'''
'''Trapezi ha ordine 2 se la funzione integranda è regolare, ma questa non è regolare sul bordo, quindi l'ordine verrà diverso'''
def monteCarlo_trapezi(d, f, N, sol):
    '''
    Parameters
    d : dimensione del problema -1
    f : funzione da integrare
    N : numero di nodi sul ogni bordo (per trapezi), numero di punti (per Monte Carlo)
    sol : soluzione esatta
    
    Returns
    Qt : quadratura con trapezi
    Qmc : quadratura con monte carlo
    Et : errore con trapezi
    Emc : errore con monte carlo
    '''
    '''SOLO GRIGLIA UNIFORME'''
    Qt = trapezi(d, f, N)
    Qmc = monte_carlo(d, f, N)
    if sol != False:
        Et = errore(Qt, sol)
        Emc = errore(Qmc, sol)
    else:
        raise Warning('Non c\'è la soluzione esatta')
        Et, Emc = 0
    return Qt, Qmc, Et, Emc

def calcolaVS(d):
    Vi, Si = 1, 2 #volume e superficie d==-1, cioè D==0
    for D in range(d+1):
        V = Si / (D + 1)
        S = 2 * np.pi * Vi
        Vi, Si = V, S
    return V, S

def trapezi(d, f, N):
    '''Regola di quadratura dei trapezi in dimensione 1 e 2'''
    if d == 2: N = int(np.sqrt(N)) #N era il numero totale di punti, ora è il numero di punti sul lato
    dx = 2 / (N - 1)
    dy = 2 / (N - 1)
    x = np.linspace(-1, 1, N)
    y = np.linspace(-1, 1, N)
    if d == 1:
        F = f(x, 0)
        F = np.where(1 - x**2 > 0, F, 0)
        Qt = np.sum(f(x, 0)) * dx #f vale 0 sui bordi, quindi non serve dividerli per 2
        # Qt = np.trapz(f(x[:N], 0), x)
    elif d == 2:
        # X, Y = np.meshgrid(x, y)
        # g = lambda x, y: x**2 + y**2
        # Qt = 0
        # for i in range(N):
        #     for j in range(N):
        #         if g(X[i, j], Y[i, j]) < 1 and g(X[i + 1, j], Y[i + 1, j]) < 1 and g(X[i, j + 1], Y[i, j + 1]) < 1 and g(X[i + 1, j + 1], Y[i + 1, j + 1]) < 1:
        #             # Qt1 = (X[i, j + 1] - X[i, j]) / 2 * (f(X[i, j], Y[i, j]) + f(X[i, j + 1], Y[i, j]))
        #             # Qt2 = (X[i, j + 1] - X[i, j]) / 2 * (f(X[i, j], Y[i + 1, j]) + f(X[i, j + 1], Y[i + 1, j]))
        #             # Qt += (Qt1 + Qt2) * (Y[i + 1, i] - Y[i, j]) / 2
        #             Qt1 = f(X[i, j], Y[i, j]) + f(X[i, j + 1], Y[i, j])
        #             Qt2 = f(X[i, j], Y[i, j]) + f(X[i, j], Y[i + 1, j])
        #             Qt += (Qt1 + Qt2) * (Y[i + 1, i] - Y[i, j]) * (X[i, j + 1] - X[i, j]) / 4
        
        
        X, Y = np.meshgrid(x, y)
        F = f(X, Y)
        F = np.where(1 - X**2 - Y**2 > 0, F, 0)
        
        #Metodo mio
        Qt = np.sum(F) * dx * dy #f vale 0 sui bordi, quindi non serve calcolarli o dividerli
        
        #Con funzione di python
        # Qt = np.trapz(np.trapz(F, y, axis=1), x, axis=0)
        
        #Considera anche i bordi
        # # Calcolo dei punti interni alla griglia
        # X_int = X[1:-1, 1:-1]
        # Y_int = Y[1:-1, 1:-1]
        # # Calcolo dei contributi dei nodi interni
        # F = lambda x, y, f: np.where(1 - x**2 - y**2 > 0, f(x, y), 0)
        # Qt_int = np.sum(F(X_int, Y_int, f))
        # # Calcolo dei contributi dei nodi sui bordi
        # Qt_bor = (np.sum(F(x, -1, f)) + np.sum(F(x, 1, f)) + np.sum(F(-1, y, f)) + np.sum(F(1, y, f))) - 4 * F(-1, -1, f) - 4 * F(1, 1, f) - 4 * F(-1, 1, f) - 4 * F(1, -1, f)
        # # Calcolo dell'integrale approssimato
        # Qt = (dx * dy / 2) * (F(-1, -1, f) + F(-1, 1, f) + F(1, -1, f) + F(1, 1, f) + 2 * (Qt_int + Qt_bor))
    return Qt

def monte_carlo(d, f, N):
    x = np.random.uniform(-1, 1, N)
    y = np.random.uniform(-1, 1, N)
    F = f(x, y)
    if d == 2:
        F = np.where(x**2+y**2<=1, F, 0)
    Qmc = 2**d * np.sum(F) / N
    return Qmc

def errore(Q, q):
    return abs(Q - q)

def grafErr(Et, Emc, N, dim):
    plt.title('Convergenza')
    plt.loglog(range(N), Emc)
    plt.loglog(range(N), Et)
    plt.legend(['Err Monte Carlo', 'Err Trapezi'])    
    
    
    
def creaJ(Nt, N, M, dim):
    Jj = np.random.randint(0, N, [Nt, N, M, dim])
    for d in range(dim):
        for n in range(Nt):
            for i in range(N):
                # Jj[n, i] = np.array(rnd.sample(range(N), M))[:, np.newaxis] #Per M vicini a N
                while len(set(Jj[n, i, :, d])) != M: #Per M << N
                    Jj[n, i, :, d] = np.random.randint(0, N, [1, M])
    return Jj

def mean_field(N, M, x0, T, dt, interazione, eps, dim):
    '''
    Parameters
    N : numero di opinioni
    M : numero di opinioni con cui mediare
    x0 : opinioni iniziali
    T : tempo finale
    dt : passo temporale
    interazione : simmetrica o non-simmetrica
    eps : parametro di confidenza
    dim : dimensione del problema

    Returns
    x : opinioni Nt+1 x N

    '''
    if interazione == 1:#Interazioni simmetriche
        Sigma = lambda Nij: np.array(M) #non cambia nel tempo
    elif interazione == 2:#Interazioni non-simmetriche
        Sigma = lambda Nij: np.sum(Nij, axis = 0) #calcolo sigma come il numero di opinioni vicine ad ogni agente
    else:
        raise ValueError("method not matched!")
    f = lambda z: np.sum(x[n] == z) / (N * dim) # 1
    Nt = int(T / dt) #numero di nodi temporali
    x = np.zeros((Nt + 1, N, dim)) #opinioni
    x[0] = x0
    M0, M1, M2 = np.zeros(Nt), np.zeros((Nt, dim)), np.zeros((Nt, dim, dim))
    # Costruisco la matrice di indici casuali
    Jj = creaJ(Nt, N, M, dim)
    for n in range(Nt):
        # Costruisco la matrice di indici casuali
        J = Jj[n]
        Nij = np.array([np.abs(x[n, :, d] - x[n, J[:, :, d], d].T) for d in range(dim)])
        Nij = norm(Nij, axis = 0) <= eps
        
        # sigma = np.sum(Nij, axis = 1) # / M ?????
        # A = (Nij.T / sigma) # dim(A) == N x M
        
        sigma = Sigma(Nij)
        # sigma = np.sum(Nij, axis = 0) # / N non-simmetrica
        A = (Nij / sigma).T # dim(A) == N x M
        
        
        A = np.where(np.isnan(A), 0, A)
        Am = np.sum(A, axis = 1) # media di A, dim(Am) = N
        xm = np.array([np.where(Am == 0, 0, np.sum(A * x[n, J[:, :, d], d], axis = 1) / Am) for d in range(dim)])
        x[n + 1] = x[n] * (1 - dt * Am[:, np.newaxis]) + dt * (Am * xm).T
        
        #Momenti, f(x[n]) == 1
        M0[n] = np.sum(f(x[n]))
        M1[n] = np.mean(x[n] * f(x[n]), axis = 0)
        XN = np.transpose(x[n] * x[n, np.newaxis].T, (1, 0, 2)) #FUNZIONA, NoN tOcCaRe
        M2[n] = np.mean((XN ** 2 * f(x[n])), axis = 0)
    # Grafico
    salva = 'immagini_video/meso/mco/mco.9.7.'
    t = np.linspace(0, T, Nt+1)
    
    graf(t[:-1], M0, 'Momento 0', [0, T, 0, 1.1], salva = salva + '2.png')
    for i in range(dim):
        graf(t, x[:, :, i], f'opinioni, componente {i}')
        graf3d(x, T, dt, Nt, f'componente {i}', salva = salva + str(i) + '.png')
        graf(t[:-1], M1[:, i], f'Momento 1, componente {i}', [0, T, 0, 1.1], salva = salva + str(i+3) + '.png')
        for j in range(dim):
            graf(t[:-1], M2[:, i, j], f'Momento 2, componente {i}{j}', [0, T, 0, 1.1], salva = salva + str(i+5) + '.png')
    
    return x, M0, M1, M2
    
def graf(t, x, titolo = '', assi = [], salva = ''):
    plt.figure()
    try: plt.title(titolo)
    except: pass
    try: plt.axis(assi)
    except: pass
    plt.plot(t, x)
    # plt.savefig(salva)

def graf3d(x, T, dt, Nt, titolo='', salva = ''):
    Nx = 50 #numero di intervalli spaziali
    a, b = 0, 1
    dx = (b - a) / Nx #passo spaziale
    xc = np.arange(a + dx / 2, b + dx / 2, dx) #coordinata dei centri delle celle
    xe = np.arange(a, b + dx, dx) #coordinata degli estremi delle celle
    density = np.zeros((Nt, Nx))
    for n in range(Nt):
        for i in range(Nx - 1):
            density[n, i] = np.sum((x[n, :] >= xe[i]) & (x[n, :] <= xe[i + 1]))
        density[n, :] /= np.max(density[n, :])
    X, T = np.meshgrid(xc, np.arange(dt, T + dt, dt))
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    plt.title(titolo)
    ax.plot_surface(T, X, density, cmap='viridis')
    ax.view_init(elev=90, azim=0, roll=90)
    plt.show()
    # plt.savefig(salva)
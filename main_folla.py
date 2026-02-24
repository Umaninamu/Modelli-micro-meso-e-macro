import numpy as np
import opinione_traffico_folla as otf
'''Modello folla + ostacolo'''

problema = int(input('Scegli il problema: \n1) Formazione di corridoi \n2) Arco dietro la porta di uscita\n'))
dt = float(input('Scegli il passo temporale (consigliato 0.01): '))
T = float(input('Scegli il tempo finale (consigliato 10): '))
#numero di pedoni
N = 100
#numero di intervalli temporali
Nt = int(T / dt) 
#matrici posizioni e velocita: tempo, pedone, coordinate
x = np.zeros((Nt + 1, N, 2))
v = np.zeros((Nt + 1, N, 2))
#velocità desiderata
vDes = np.random.normal(1.34, 0.26, N)
if problema == 1:
    #direzioni desiderate
    e1 = np.tile([1, 0], (N // 2, 1))
    e2 = np.tile([-1, 0], (N // 2, 1))
    dirDes = np.vstack((e1, e2)) #direzione desiderata, np.vstack aggiunge il secondo elemento alla fine del primo in colonna
    #posizioni iniziali
    x[0][:N//2] = np.random.uniform(low = [-5, -2], high = [-3, 2], size = (N // 2, 2))
    x[0][N//2:] = np.random.uniform(low = [3, -2], high = [5, 2], size = (N // 2, 2))
    #velocita iniziali
    v[0][:N//2] = np.tile([1, 0], (N // 2, 1))
    v[0][N//2:] = np.tile([-1, 0], (N // 2, 1))
    #Muri   [intervallo su x, intervallo su y]
    Wx = [-10, 10] #lunghezza massima muro sulle x
    Wy = [-2.1, 2.1] #lunghezza massima muro sulle y
    Wd = [[Wx[0], Wx[1]], Wy[0]] #muro in basso
    Wu = [[Wx[0], Wx[1]], Wy[1]] #muro in alto
    Wl = [Wx[0], [Wy[0], Wy[1]]] #muro a sinistra
    Wr = [Wx[1], [Wy[0], Wy[1]]] #muro a destra
    Wsinistra = [Wl] #muri a sinistra del pedone
    Wdestra = [Wr] #muri a destra del pedone
    Walto = [Wu] #Muri in alto del pedone
    Wbasso = [Wd] #Muri in basso del pedone
    #Parametri
    Ap = np.array([200] * N)
    Aw = np.array([200] * N)
    B = np.array([0.08] * N)
    m = np.array([1] * N)
    tau = np.array([0.1] * N)
    K, k = 0, 0
    r = np.array([0.025] * N)
    seguiPorta = 0 #0 se non c'è la porta, 1 se la direzione è verso la porta
    P, Wp = 0, 0 #Non sara usata

elif problema == 2:
    #direzioni desiderate saranno calcolate all'inizio del programma
    dirDes = np.zeros((2, N))
    #posizioni iniziali
    x[0] = np.random.uniform(low = [-5, -2], high = [-3, 2], size = (N, 2))
    #velocita iniziali
    v[0] = np.tile([1, 0], (N, 1))
    #Muri   [intervallo su x, intervallo su y]
    Wx = [-6, 0] #lunghezza muro sulle x
    Wy = [-2.1, 2.1] #lunghezza muro sulle y
    P = [Wx[1], (Wy[0] + Wy[1]) / 2] #coordinate della porta
    #Ampiezza della porta
    porta = float(input('Scegli l\'ampiezza della porta (consigliato 0.05): '))
    Wd = [[Wx[0], Wx[1]], Wy[0]] #muro in basso
    Wu = [[Wx[0], Wx[1]], Wy[1]] #muro in alto
    Wl = [Wx[0], [Wy[0], Wy[1]]] #muro a sinistra
    Wr2 = [Wx[1], [Wy[0]+P[1], -porta+P[1]]] #muro a destra sotto la porta
    Wp = [np.inf, [-porta+P[1], porta+P[1]]] #porta a destra
    Wr1 = [Wx[1], [porta+P[1], Wy[1]+P[1]]] #muro a destra sopra la porta
    
    Wsinistra = [Wl] #muri a sinistra del pedone
    Wdestra = [Wr1, Wp, Wr2] #muri a destra del pedone
    Walto = [Wu] #Muri in alto del pedone
    Wbasso = [Wd] #Muri in basso del pedone
    ost = input('Vuoi un ostacolo davanti la porta? (1==si) ')
    if ost in ['si', '1']:
        Wostu = [[Wx[1]-0.8, Wx[1]-0.3], Wy[0]+2] #muro ostacolo in basso. è in alto rispetto al pedone
        Wostd = [[Wx[1]-0.8, Wx[1]-0.3], Wy[1]-2] #muro ostacolo in alto. è in basso rispetto al pedone
        Wostr = [Wx[1]-0.8, [Wy[0]+2, Wy[1]-2]] #muro ostacolo a sinistra. è a destra rispetto al pedone
        Wostl = [Wx[1]-0.3, [Wy[0]+2, Wy[1]-2]] #muro ostacolo a destra. è a sinistra rispetto al pedone
        Wsinistra += [Wostl]
        Wdestra += [Wostr]
        Walto += [Wostu]
        Wbasso += [Wostd]
    #Parametri
    Aw = np.array([200] * N)
    Ap = np.array([10] * N)
    B = np.array([0.08] * N)
    m = np.array([1] * N)
    tau = np.array([0.05] * N)
    K, k = 1.2, 2.4
    r = np.array([0.025] * N)
    seguiPorta = 1 #0 se non c'è la porta, 1 se la direzione è verso la porta

W = [Walto, Wbasso, Wsinistra, Wdestra]
x, v, movie = otf.crowd_social_force_numsol(N, Nt, dt, x, v, r, m, tau, Ap, Aw, B, K, k, W, vDes, dirDes, seguiPorta, P, Wp, Wx, Wy)
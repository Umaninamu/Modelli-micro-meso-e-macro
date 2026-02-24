import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as anm

def creaDist(x):
    xt = x[:, 0, np.newaxis] - x[np.newaxis, :, 0] #matrice delle distanze per la coordinata x, xt[i,j] = x[j] - x[i]
    yt = x[:, 1, np.newaxis] - x[np.newaxis, :, 1] #matrice delle distanze per la coordinata y
    zt = x[:, 2, np.newaxis] - x[np.newaxis, :, 2] #matrice delle distanze per la coordinata z
    Dist = np.linalg.norm(np.dstack((xt, yt, zt)), axis = 2) #Matrice delle distanze
    return Dist

def creaA(x, K, s, beta, eps):
    #funzione che dipende dalla distanza
    csi = lambda y, mask: np.where(mask, K / ((s ** 2 + y) ** beta), 0)
    #Crea la matrice delle distanze
    Dist = creaDist(x)
    if eps > 0: #eps = 0 se non va usata
        mask = (Dist <= eps)
        Dist = Dist * mask
    else:
        mask = np.ones_like(Dist)
    # Crea la matrice delle adiacenze A
    A = csi(Dist ** 2, mask)
    return A

def videoStormo(x, dt, Nt):
    #Visualizza lo stormo
    fig = plt.figure()
    ax = fig.add_subplot(projection = '3d')
    xmin = np.min(x)
    xmax = np.max(x)
    def update(i):
        ax.clear()
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(xmin, xmax)
        ax.set_zlim(xmin, xmax)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f'Tempo: {i*dt:.2f}')
        ax.scatter(x[i,:,0], x[i,:,1], x[i,:,2], c='b')
    movie = anm.FuncAnimation(fig, update, frames = Nt+1, interval = dt*1000)
    #Mostra il grafico finale
    plt.show()
    return movie

def grafComponenti(titolo, t, xlabel, cx, ylabelx, cy, ylabely, cz, ylabelz):
    #Grafico sulle componenti
    plt.figure()
    plt.title(titolo)
    plt.subplot(3, 1, 1)
    plt.plot(t, cx, linewidth = 0.8)
    plt.xlabel(xlabel)
    plt.ylabel(ylabelx)
    plt.subplot(3, 1, 2)
    plt.plot(t, cy, linewidth = 0.8)
    plt.xlabel(xlabel)
    plt.ylabel(ylabely)
    plt.subplot(3, 1, 3)
    plt.plot(t, cz, linewidth = 0.8)
    plt.xlabel(xlabel)
    plt.ylabel(ylabelz)

N = int(input("Scegli il numero di uccelli: "))
d = int(input('''Scegli la distribuzione iniziale per la posizione e la velocità: \n1) Uniforme (Simmetrica) \n2) Normale (Simmetrica) 
3) Esponenziale (Non simmetrica, Normalizzata) \n4) Weibull (Non simmetrica, Normalizzata) \n'''))
T = float(input('Scegli il tempo finale: '))
dt = float(input('Scegli il passo temporale (consigliato non piu di 1000 iterazioni): '))
beta = float(input('Scegli il parametro per l\'adiacenza beta tra 0 e 1: '))
eps = float(input('Scegli il raggio di visibilità (inserire 0 se non lo si vuole usare): '))

# Definizione dei parametri
K, s = 1, 1
Nt = int(T / dt) #Numero intervalli temporali
T = Nt * dt #ricalcolo il tempo finale

# Inizializzazione delle posizioni e velocità degli uccelli
x = np.zeros((Nt + 1, N, 3))
v = np.zeros((Nt + 1, N, 3)) #velocita per componenti
# vv = np.zeros((Nt, N)) #vettore delle velocita
if d == 1: #Uniforme
    x[0] = np.random.uniform(0, 1, (N, 3)) * (-1) ** np.random.randint(0, 2, (N, 3)) #randomizza il segno
    v[0] = np.random.uniform(0, 1, (N, 3)) * (-1) ** np.random.randint(0, 2, (N, 3))
elif d == 2: #Normale
    x[0] = np.random.normal(0.5, pow(0.3, 4), (N, 3)) * (-1) ** np.random.randint(0, 2, (N, 3))
    v[0] = np.random.normal(0.5, pow(0.3, 4), (N, 3)) * (-1) ** np.random.randint(0, 2, (N, 3))
elif d == 3:
    x0 = np.random.exponential(1, (N, 3)) * (-1) ** np.random.randint(0, 2, (N, 3))
    x[0] = x0 / np.max(x0) #non sono compese tra 0 e 1, quindi normalizzo
    v0 = np.random.exponential(1, (N, 3)) * (-1) ** np.random.randint(0, 2, (N, 3))
    v[0] = v0 / np.max(v0) #non sono compese tra 0 e 1, quindi normalizzo
elif d == 4:
    x0 = np.random.weibull(1.5, (N, 3)) * (-1) ** np.random.randint(0, 2, (N, 3))
    x[0] = x0 / np.max(x0) #non sono compese tra 0 e 1, quindi normalizzo
    v0 = np.random.weibull(1.5, (N, 3)) * (-1) ** np.random.randint(0, 2, (N, 3))
    v[0] = x0 / np.max(v0) #non sono compese tra 0 e 1, quindi normalizzo
else:
   raise ValueError("distribution not found!")
# Simulazione del modello
for n in range(Nt):
    # Creo la matrice delle adiacenze A
    A = creaA(x[n], K, s, beta, eps)
    # Costruisco L e D matrice diagonale con entrate uguali alla somma di tutta la riga di A
    D = np.diag(np.sum(A, axis = 0))
    L = D - A
    # Aggiorna le velocità degli uccelli
    Ln = L / np.linalg.norm(L)
    v[n + 1] = v[n] - np.dot(Ln, v[n])
    # Aggiorna le posizioni degli uccelli
    x[n + 1] = x[n] + dt * v[n]

'''GRAFICI'''
#Visualizza lo stormo
movie = videoStormo(x, dt, Nt)
t = [i * dt for i in range(Nt + 1)] #nodi temporali
#grafico delle componenti della posizione e della velocità
grafComponenti('Componenti della posizione', t, 'tempo', x[:, :, 0], 'x', x[:, :, 1], 'y', x[:, :, 2], 'z')
grafComponenti('Componenti della velocità', t, 'tempo', v[:, :, 0], 'vx', v[:, :, 1], 'vy', v[:, :, 2], 'vz')
#Grafici delle componenti media e varianza
MeanX = np.mean(x, axis = 1)
VarX = np.var(x, axis = 1)
MeanV = np.mean(v, axis = 1)
VarV = np.var(v, axis = 1)
grafComponenti('Media delle componenti della posizione', t, 'tempo', MeanX[:, 0], 'media x', MeanX[:, 1], 'media y', MeanX[:, 2], 'media z')
grafComponenti('Media delle componenti della velocità', t, 'tempo', MeanV[:, 0], 'media vx', MeanV[:, 1], 'media vy', MeanV[:, 2], 'media vz')
grafComponenti('Varianza delle componenti della posizione', t, 'tempo', VarX[:, 0], 'var x', VarX[:, 1], 'var y', VarX[:, 2], 'var z')
grafComponenti('Varianza delle componenti della velocita', t, 'tempo', VarV[:, 0], 'var vx', VarV[:, 1], 'var vy', VarV[:, 2], 'var vz')

import os
import sys
import numpy as np
import math as mt
import matplotlib.pyplot as plt


class Reshaper:
    @staticmethod
    def vecs2grid(vecs):
        grid = np.array(np.meshgrid(*vecs, indexing='ij'))
        return grid.reshape(len(vecs), -1).T


class LinAlg:
    @staticmethod
    def myLinearRegress(A, y):
        coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        return coef


reshaper = Reshaper()
linAlg = LinAlg()


class pce:
    def __init__(self, fVal, xi, pceDict, nQList=[], verbose=True):
        self.fVal = fVal
        self.xi = xi
        self.nQList = nQList
        self.pceDict = pceDict
        self.verbose = verbose
        self._info()
        self._pceDict_corrector()
        self.cnstrct()

    def _info(self):
        obligKeyList = ['p', 'distType', 'sampleType', 'pceSolveMethod']
        self.obligKeyList = obligKeyList
        self.LMax_def = 10
        if self.fVal.ndim > 1:
            raise ValueError("fVal should be a 1D numpy array of size n.")
        self.availDist = ['Unif', 'Norm']

    def _pceDict_corrector(self):
        for key_ in self.obligKeyList:
            if key_ not in self.pceDict:
                raise KeyError("%s is missing from pceDict." % key_)
        self.p = self.pceDict['p']
        self.distType = self.pceDict['distType']
        self.sampleType = self.pceDict['sampleType']
        self.pceSolveMethod = self.pceDict['pceSolveMethod']

        if len(self.distType) != self.p:
            raise ValueError("Provide %d 'distType' for the random parameter" % self.p)
        if len(self.nQList) > 0 and len(self.nQList) != self.p:
            raise ValueError("For 'truncMethod':'TP', nQList of the length p=%d is needed." % self.pceDict['p'])
        if len(self.xi) > 0:
            if self.xi.ndim != 2:
                raise ValueError("Wrong dimension: xi must be a 2D numpy array.")
            else:
                if self.xi.shape[1] != self.p:
                    raise ValueError("Second dimension of xi should be equal to p")

        if 'truncMethod' not in self.pceDict:
            if self.pceDict['p'] != 1:
                raise KeyError("'truncMethod' is missing from pceDict.")
            else:
                if self.pceDict['pceSolveMethod'] == 'Projection':
                    if self.pceDict['sampleType'] != 'GQ':
                        self.pceDict['pceSolveMethod'] = 'Regression'
        else:
            if self.pceDict['p'] > 1:
                if self.pceDict['truncMethod'] == 'TO':
                    if 'pceSolveMethod' not in self.pceDict or self.pceDict['pceSolveMethod'] != 'Regression':
                        self.pceDict['pceSolveMethod'] = 'Regression'
                if self.pceDict['truncMethod'] == 'TP':
                    if 'sampleType' not in self.pceDict or self.pceDict['sampleType'] != 'GQ':
                        self.pceDict['pceSolveMethod'] = 'Regression'
                if self.pceDict['pceSolveMethod'] == 'Regression' and self.pceDict['truncMethod'] != 'TP':
                    if 'LMax' not in self.pceDict:
                        self.pceDict.update({'LMax': self.LMax_def})
        if 'LMax' in self.pceDict.keys():
            self.LMax = self.pceDict['LMax']
        if self.p > 1:
            self.truncMethod = self.pceDict['truncMethod']
        for distType_ in self.distType:
            if distType_ not in self.availDist:
                raise ValueError("Invalid 'distType'!")

    @classmethod
    def mapToUnit(self, x_, xBound_):
        xi_ = (2. * (x_ - xBound_[0]) / (xBound_[1] - xBound_[0]) - 1.)
        return xi_

    @classmethod
    def mapFromUnit(self, xi_, xBound_):
        xi_ = np.array(xi_, copy=False, ndmin=1)
        x_ = (0.5 * (xi_ + 1.0) * (xBound_[1] - xBound_[0]) + xBound_[0])
        return x_

    @classmethod
    def gqPtsWts(self, n_, type_):
        if type_ == 'Unif':
            x_ = np.polynomial.legendre.leggauss(n_)
        elif type_ == 'Norm':
            x_ = np.polynomial.hermite_e.hermegauss(n_)
        quads = x_[0]
        weights = x_[1]
        return quads, weights

    @classmethod
    def map_xi2q(self, xi_, xAux_, distType_):
        if distType_ == 'Unif':
            x_ = mapFromUnit(xi_, xAux_)
        elif distType_ == 'Norm':
            x_ = xAux_[0] + xAux_[1] * xi_
        return x_

    @classmethod
    def basis(self, n_, xi_, distType_):
        if distType_ == 'Unif':
            psi = np.polynomial.legendre.legval(xi_, [0] * n_ + [1])
        elif distType_ == 'Norm':
            psi = np.polynomial.hermite_e.hermeval(xi_, [0] * n_ + [1])
        return psi

    @classmethod
    def basisNorm(self, k_, distType_, nInteg=10000):
        if distType_ == 'Unif':
            xi_ = np.linspace(-1, 1, nInteg)
        elif distType_ == 'Norm':
            xi_ = np.linspace(-5, 5, nInteg)
        psi_k_ = self.basis(k_, xi_, distType_)
        psiNorm = np.linalg.norm(psi_k_, 2)
        return psiNorm

    @classmethod
    def density(self, xi_, distType_):
        if distType_ == 'Unif':
            pdf_ = 0.5 * np.ones(xi_.shape[-1])
        elif distType_ == 'Norm':
            pdf_ = np.exp(-0.5 * xi_ ** 2.) / mt.sqrt(2 * mt.pi)
        return pdf_

    def _gqInteg_fac(self, distType_):
        if distType_ == 'Unif':
            fac_ = 0.5
        elif distType_ == 'Norm':
            fac_ = 1. / mt.sqrt(2 * mt.pi)
        return fac_

    def cnstrct(self):
        if self.p == 1:
            self.cnstrct_1d()
        elif self.p > 1:
            self.cnstrct_pd()

    def cnstrct_1d(self):
        if self.sampleType == 'GQ' and self.pceSolveMethod == 'Projection':
            self.cnstrct_GQ_1d()
        else:
            if 'LMax' in self.pceDict.keys():
                self.LMax = self.pceDict['LMax']
            else:
                self.LMax = len(self.fVal)
                self.pceDict['LMax'] = self.LMax
            self.cnstrct_nonGQ_1d()

    def cnstrct_GQ_1d(self):
        nQ = len(self.fVal)
        distType_ = self.distType[0]
        xi, w = self.gqPtsWts(nQ, distType_)
        K = nQ
        fCoef = np.zeros(nQ)
        sum2 = []
        fac_ = self._gqInteg_fac(distType_)
        for k in range(K):
            psi_k = self.basis(k, xi, distType_)
            sum1 = np.sum(self.fVal[:K] * psi_k[:K] * w[:K] * fac_)
            sum2_ = np.sum((psi_k[:K]) ** 2. * w[:K] * fac_)
            fCoef[k] = sum1 / sum2_
            sum2.append(sum2_)
        fMean = fCoef[0]
        fVar = np.sum(fCoef[1:] ** 2. * sum2[1:])
        self.coefs = fCoef
        self.fMean = fMean
        self.fVar = fVar

    def cnstrct_nonGQ_1d(self):
        nQ = len(self.fVal)
        K = self.LMax
        distType_ = self.distType[0]
        nData = len(self.fVal)
        A = np.zeros((nData, K))
        sum2 = []
        xi_aux, w_aux = self.gqPtsWts(K + 1, distType_)
        fac_ = self._gqInteg_fac(distType_)
        for k in range(K):
            psi_aux = self.basis(k, xi_aux, distType_)
            for j in range(nData):
                A[j, k] = self.basis(k, self.xi[j], distType_)
            sum2.append(np.sum((psi_aux[:K + 1]) ** 2. * w_aux[:K + 1] * fac_))
        fCoef = linAlg.myLinearRegress(A, self.fVal)
        fMean = fCoef[0]
        fVar = np.sum(fCoef[1:] ** 2. * sum2[1:])
        self.coefs = fCoef
        self.fMean = fMean
        self.fVar = fVar

    def cnstrct_pd(self):
        if self.sampleType == 'GQ' and self.truncMethod == 'TP':
            self.cnstrct_GQTP_pd()
        else:
            self.cnstrct_nonGQTP_pd()

    def cnstrct_GQTP_pd(self):
        distType = self.distType
        p = self.p
        xi = []
        w = []
        fac = []
        K = 1
        for i in range(p):
            xi_, w_ = self.gqPtsWts(self.nQList[i], distType[i])
            xi.append(xi_)
            w.append(w_)
            K *= self.nQList[i]
            fac.append(self._gqInteg_fac(distType[i]))
        nData = len(self.fVal)
        if K != nData:
            raise ValueError("K=%d is not equal to nData=%d" % (K, nData))
        kSet = []
        kGlob = np.arange(K)
        kLoc = kGlob.reshape(self.nQList, order='F')
        for i in range(K):
            k_ = np.where(kLoc == kGlob[i])
            kSet_ = []
            for j in range(p):
                kSet_.append(k_[j][0])
            kSet.append(kSet_)
        fCoef = np.zeros(K)
        sum2 = []
        fVal_ = self.fVal.reshape(self.nQList, order='F').T
        for k in range(K):
            psi_k = []
            for j in range(p):
                psi_k.append(self.basis(kSet[k][j], xi[j], distType[j]))
            sum1 = np.matmul(fVal_, (psi_k[0] * w[0])) * fac[0]
            sum2_ = np.sum(psi_k[0] ** 2 * w[0]) * fac[0]
            for i in range(1, p):
                num_ = (psi_k[i] * w[i])
                sum1 = np.matmul(sum1, num_) * fac[i]
                sum2_ *= np.sum(psi_k[i] ** 2 * w[i]) * fac[i]
            fCoef[k] = sum1 / sum2_
            sum2.append(sum2_)
        if self.pceDict['pceSolveMethod'] == 'Regression':
            xiGrid = reshaper.vecs2grid(xi)
            A = np.zeros((nData, K))
            for k in range(K):
                aij_ = self.basis(kSet[k][0], xiGrid[:, 0], distType[0])
                for i in range(1, p):
                    aij_ *= self.basis(kSet[k][i], xiGrid[:, i], distType[i])
                A[:, k] = aij_
            fCoef = linAlg.myLinearRegress(A, self.fVal)
        fMean = fCoef[0]
        fVar = np.sum(fCoef[1:] ** 2. * sum2[1:])
        self.coefs = fCoef
        self.fMean = fMean
        self.fVar = fVar
        self.kSet = kSet

    def cnstrct_nonGQTP_pd(self):
        p = self.p
        distType = self.distType
        xiGrid = self.xi
        if self.truncMethod == 'TO':
            LMax = self.LMax
        if self.pceSolveMethod != 'Regression':
            raise ValueError("only Regression method can be used for PCE with Total Order truncation method.")
        if self.truncMethod == 'TO':
            K = int(mt.factorial(LMax + p) / (mt.factorial(LMax) * mt.factorial(p)))
            Nmax = (LMax + 1) ** p
            kOrderList = [LMax + 1] * p
        elif self.truncMethod == 'TP':
            K = np.prod(np.asarray(self.nQList))
            Nmax = K
            kOrderList = self.nQList
        xiAux = []
        wAux = []
        fac = []
        for i in range(p):
            xi_, w_ = self.gqPtsWts(self.nQList[i], distType[i])
            xiAux.append(xi_)
            wAux.append(w_)
            fac.append(self._gqInteg_fac(distType[i]))
        kSet = []
        kGlob = np.arange(Nmax)
        kLoc = kGlob.reshape(kOrderList, order='F')
        for i in range(Nmax):
            k_ = np.where(kLoc == kGlob[i])
            kSet_ = []
            for j in range(p):
                kSet_.append(k_[j][0])
            if (self.truncMethod == 'TO' and sum(kSet_) <= LMax) or self.truncMethod == 'TP':
                kSet.append(kSet_)
        nData = len(self.fVal)
        A = np.zeros((nData, K))
        sum2 = []
        for k in range(K):
            psi_k_ = self.basis(kSet[k][0], xiAux[0], distType[0])
            sum2_ = np.sum(psi_k_ ** 2 * wAux[0]) * fac[0]
            aij_ = self.basis(kSet[k][0], xiGrid[:, 0], distType[0])
            for i in range(1, p):
                aij_ *= self.basis(kSet[k][i], xiGrid[:, i], distType[i])
                psi_k_ = self.basis(kSet[k][i], xiAux[i], distType[i])
                sum2_ *= np.sum(psi_k_ ** 2 * wAux[i]) * fac[i]
            A[:, k] = aij_
            sum2.append(sum2_)
        fCoef = linAlg.myLinearRegress(A, self.fVal)
        fMean = fCoef[0]
        fVar = 0.0
        for k in range(1, K):
            fVar += fCoef[k] * fCoef[k] * sum2[k]
        self.coefs = fCoef
        self.fMean = fMean
        self.fVar = fVar
        self.kSet = kSet


class pceEval:
    def __init__(self, coefs, xi, distType, kSet=[]):
        self.coefs = coefs
        self.xi = xi
        self.distType = distType
        self.kSet = kSet
        self._info()
        self.eval()

    def _info(self):
        p = len(self.distType)
        self.p = p
        K = len(self.coefs)
        self.K = K
        self.availDist = ['Unif', 'Norm']
        distType_ = self.distType
        for distType__ in distType_:
            if distType__ not in self.availDist:
                raise ValueError("Invalid 'distType'!")

    def eval(self):
        if self.p == 1:
            self.eval_1d()
        elif self.p > 1:
            self.eval_pd()

    def eval_1d(self):
        fpce = []
        xi_ = self.xi[0]
        for i in range(xi_.size):
            sum1 = 0.0
            for k in range(self.K):
                sum1 += self.coefs[k] * pce.basis(k, xi_[i], self.distType[0])
            fpce.append(sum1)
        self.pceVal = np.asarray(fpce)

    def eval_pd(self):
        p = self.p
        K = self.K
        for k in range(K):
            a_ = self.coefs[k] * pce.basis(self.kSet[k][0], self.xi[0], self.distType[0])
            for i in range(1, p):
                b_ = pce.basis(self.kSet[k][i], self.xi[i], self.distType[i])
                a_ = np.matmul(np.expand_dims(a_, axis=a_.ndim), b_[None, :])
            if k > 0:
                A += a_
            else:
                A = a_
        fpce = A
        self.pceVal = fpce


class convPlot:
    def __init__(self, coefs, distType, kSet=[], convPltOpts=[]):
        self.coefs = coefs
        self.distType = distType
        self.kSet = kSet
        self.convPltOpts = convPltOpts
        self._get_info()
        self.pceConv()
        self.pceConvPlot()

    def _get_info(self):
        if len(self.kSet) == 0:
            p = 1
        else:
            p = len(self.distType)
        self.p = p
        K = len(self.coefs)
        self.K = K
        self.availDist = ['Unif', 'Norm']
        if self.p == 1:
            distType_ = [self.distType]
        else:
            distType_ = self.distType
        for distType__ in distType_:
            if distType__ not in self.availDist:
                raise ValueError("Invalid 'distType'!")

    def pceConv(self):
        K = self.K
        if self.p == 1:
            distType_ = [self.distType]
            kSet_ = [[i] for i in range(K)]
        else:
            kSet_ = self.kSet
            distType_ = self.distType
        kMag = [sum(kSet_[i]) for i in range(K)]
        termNorm = []
        for ik in range(K):
            PsiNorm = 1.0
            for ip in range(self.p):
                k_ = kSet_[ik][ip]
                PsiNorm *= pce.basisNorm(k_, distType_[ip])
            termNorm.append(abs(self.coefs[ik]) * PsiNorm)
            termNorm0 = termNorm[0]
        self.kMag = kMag
        self.pceConvIndic = termNorm / termNorm0

    def pceConvPlot(self):
        plt.figure(figsize=(10, 5))
        plt.semilogy(self.kMag, self.pceConvIndic, 'ob', fillstyle='none')
        plt.xlabel(r'$|\mathbf{k}|$', fontsize=18)
        plt.ylabel(r'$|\hat{f}_\mathbf{k}|\, ||\Psi_{\mathbf{k}(\mathbf{\xi})}||_2/|\hat{f}_0|$', fontsize=18)
        plt.xticks(ticks=self.kMag, fontsize=17)
        plt.yticks(fontsize=17)
        plt.grid(alpha=0.3)
        if self.convPltOpts:
            if 'ylim' in self.convPltOpts:
                plt.ylim(self.convPltOpts['ylim'])
            fig = plt.gcf()
            DPI = fig.get_dpi()
            fig.set_size_inches(800 / float(DPI), 400 / float(DPI))
            figDir = self.convPltOpts['figDir']
            if not os.path.exists(figDir):
                os.makedirs(figDir)
            outName = self.convPltOpts['figName']
            plt.savefig(figDir + outName + '.pdf', bbox_inches='tight')
            plt.show()
        else:
            plt.show()


if __name__ == "__main__":
    x_train = np.linspace(-1, 1, 10).reshape(-1, 1)
    y_train = (x_train ** 2 + 2 * x_train + 1).flatten()
    config = {
        'p': 1,
        'distType': ['Unif'],
        'sampleType': '',
        'pceSolveMethod': 'Regression',
        'LMax': 3
    }
    my_pce = pce(y_train, x_train, config, verbose=False)
    print("Construction successful.")
    print("Mean:", my_pce.fMean)
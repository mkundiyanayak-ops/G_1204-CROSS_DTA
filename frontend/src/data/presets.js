export const PRESETS = [
  {
    id: 1,
    title: 'Imatinib + BCR-ABL',
    desc: 'Leukemia target',
    smiles:
      'CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5',
    protein:
      'SPNYDKWEMERTDITMKHKLGGGQYGEVYEGVWKKYSLTVAVKTLKEDTMEVEEFLKEAAVMKEIKHPNLVQLLGVCTREPPFYIITEFMTYGNLLDYLRECNRQEVSAVVLLYMATQISSAMEYLEKKNFIHRDLAARNCLVGENHLVKVADFGLSRLMTGDTYTAHAGAKFPIKWTAPESLAYNKFSIKSDVWAFGVLLWEIATYGMSPYPGIDLSQVYELLEKDYRMERPEGCPEKVYELMRACWQWNPSDRPS',
  },
  {
    id: 2,
    title: 'Gefitinib + EGFR',
    desc: 'Lung cancer target',
    smiles:
      'COCCOC1=C(C=C2C(=C1)N=CN=C2NC3=CC(=C(C=C3)F)Cl)OCCCN4CCOCC4',
    protein:
      'MRPSGTAGAALLALLAALCPASRALEEKKVCQGTSNKLTQLGTFEDHFLSLQRMFNNCEVVLGNLEITYVQRNYDLSFLKTIQEVAGYVLIALNTVERIPLENLQIIRGNMYYENSYALAVLSNYDANKTGLKELPMRNLQEILHGAVRFSNNPALCNVESIQWRDIVSSDFLSMSMDFQNHLGSCQKCDPSCPNGSCWGAGEENCQKLTKIICAQQCSGRCRGKSPSDCCHNQCAAGCTGPRESDCLVCRKFRDEATC',
  },
  {
    id: 3,
    title: 'Sorafenib + BRAF',
    desc: 'Melanoma target',
    smiles:
      'CNC(=O)C1=NC=CC(=C1)OC2=CC=C(C=C2)NC(=O)NC3=CC(=C(C=C3)Cl)C(F)(F)F',
    protein:
      'MAALSGGGGGGAEPGQALFNGDMEPEAGAGAGAAASSAADPAIPEEVWNIKQMIKLTQEHIEALLDKFGGEHNPPSIYLDAYEEYTSKLDALQQREQQLLESLGNGTDFSVSSSASMDTVTSSSSSSLSVLPSSLSVFQNPTDVARSNPKSPQKPIVRVFLPNKQRTVVPARCGVTVRDSLKKALMMRGLIPECCAVYRIQDGEKKPIGWDTDISWLTGEELHVEVLENVPLTTHNFVRKTFFTLAFCDFCRKLLFGFRCQTCGYKFHQRCSTEVPLMCVNYDQLDLLFVSKFFEHHP',
  },
];

export const PKD_REFERENCE_RANGES = [
  { range: '< 5', label: 'Very Weak', badgeClass: 'val-very-weak' },
  { range: '5 – 6', label: 'Weak', badgeClass: 'val-weak' },
  { range: '6 – 7', label: 'Moderate', badgeClass: 'val-moderate' },
  { range: '7 – 8', label: 'Good', badgeClass: 'val-good' },
  { range: '8 – 9', label: 'Strong', badgeClass: 'val-strong' },
  { range: '9 – 10', label: 'Very Strong', badgeClass: 'val-very-strong' },
  { range: '> 10', label: 'Extremely Strong', badgeClass: 'val-extremely-strong' },
];

export function getBindingStrength(pkd) {
  if (pkd < 5.0) return { label: 'Very Weak Binding', className: 'strength-very-weak' };
  if (pkd < 6.0) return { label: 'Weak Binding', className: 'strength-weak' };
  if (pkd < 7.0) return { label: 'Moderate Binding', className: 'strength-moderate' };
  if (pkd < 8.0) return { label: 'Good Binding', className: 'strength-good' };
  if (pkd < 9.0) return { label: 'Strong Binding', className: 'strength-strong' };
  if (pkd <= 10.0) return { label: 'Very Strong Binding', className: 'strength-very-strong' };
  return { label: 'Extremely Strong Binding', className: 'strength-extremely-strong' };
}
